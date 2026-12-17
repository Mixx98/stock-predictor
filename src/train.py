"""모델 학습과 워크 포워드 검증 모듈.

- 모든 종목의 데이터를 합쳐서 학습하고, horizon마다 별도의 분류 모델을 만든다.
- 기준 모델: 항상 매수, 로지스틱 회귀(표준화는 학습 구간만으로 계산).
- 주력 모델: LightGBM 이진 분류(시드가 다른 모델의 확률 평균, 조기 종료).
- 확률 보정: 워크 포워드의 표본 외 예측으로 isotonic 보정 모델을 학습한다.
  검증 지표를 계산할 때는 각 테스트 구간보다 과거의 표본 외 예측만으로 보정한다.
- 예상 범위: LightGBM 분위수 회귀.
- 최종 확인 구간은 --use-holdout을 명시하지 않으면 어디에도 사용하지 않는다.

실행: python -m src.train [--use-holdout]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    add_experiment_argument,
    load_config,
    model_tickers,
    output_suffix,
    resolve_path,
    setup_logging,
)
from src.features import feature_columns
from src.signals import pooled_rank, signal_levels
from src.splits import (
    HOLDOUT_FOLD_NAME,
    Fold,
    early_stopping_split,
    split_holdout,
    walk_forward_folds,
)

logger = logging.getLogger(__name__)

# 보고서에 표시할 (모델 이름, 표본 외 예측 열, 매수 신호 방식)
# 신호 방식: threshold = 확률 ≥ buy_threshold, rank = 순위가 상위 buy_top_fraction 이내
MODEL_COLUMNS: list[tuple[str, str, str]] = [
    ("항상 매수", "p_always", "threshold"),
    ("로지스틱 회귀", "p_logit", "threshold"),
    ("LightGBM(보정 전)", "p_lgbm_raw", "threshold"),
    ("LightGBM(보정 후)", "p_lgbm", "threshold"),
    ("LightGBM(순위 신호)", "p_lgbm_raw", "rank"),
]
ACCURACY_THRESHOLD = 0.5  # 정확도 계산에서 확률을 0/1로 바꾸는 기준(확률의 정의상 중간값)


def quantile_column(q: float) -> str:
    """분위수 예측 열 이름(예: 0.1 → q10)."""
    return f"q{int(round(q * 100)):02d}"


# --------------------------------------------------------------------------- 데이터


def load_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """변수와 라벨 parquet을 읽어서 (date, ticker)로 합친다."""
    processed = resolve_path(config["paths"]["processed_dir"])
    features = pd.read_parquet(processed / "features.parquet")
    labels = pd.read_parquet(processed / "labels.parquet")
    feature_cols = feature_columns(features)
    df = features.merge(labels, on=["date", "ticker"], how="inner", validate="one_to_one")
    # parquet에 다른 실험용 종목이 들어 있어도 이번 설정의 종목만 사용한다.
    wanted = model_tickers(config)
    missing = sorted(set(wanted) - set(df["ticker"].unique()))
    if missing:
        raise ValueError(
            f"변수·라벨 파일에 없는 종목이 있습니다: {missing}. "
            "같은 --experiment 옵션으로 fetch_data, features, labels를 먼저 실행하세요."
        )
    df = df[df["ticker"].isin(wanted)]
    return df.sort_values(["date", "ticker"]).reset_index(drop=True), feature_cols


def data_fingerprint(df: pd.DataFrame) -> str:
    """학습에 쓴 데이터의 지문(해시 앞 16자리).

    야후의 수정 가격은 받을 때마다 미세하게 달라지므로(약 100만분의 1, 실제 비교로 확인),
    두 실험이 같은 데이터로 실행됐는지 이 값으로 구분한다.
    """
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def horizon_rows(df: pd.DataFrame, feature_cols: list[str], horizon: int) -> pd.DataFrame:
    """해당 horizon의 학습·평가에 쓸 수 있는 행(변수와 라벨이 모두 있는 행)만 남긴다."""
    mask = df[feature_cols].notna().all(axis=1) & df[f"label_{horizon}"].notna()
    return df[mask]


# --------------------------------------------------------------------------- 학습


def lgbm_params(
    config: dict[str, Any], objective: str, seed: int, alpha: float | None = None
) -> dict[str, Any]:
    """설정의 LightGBM 매개변수에 목적 함수와 시드를 더한다."""
    params: dict[str, Any] = dict(config["model"]["lgbm_params"])
    params.update(
        {
            "objective": objective,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
    )
    if objective == "binary":
        params["metric"] = "binary_logloss"
    elif objective == "quantile":
        params["metric"] = "quantile"
        params["alpha"] = alpha
    else:
        raise ValueError(f"지원하지 않는 objective: {objective}")
    return params


def fit_booster(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    params: dict[str, Any],
    config: dict[str, Any],
) -> lgb.Booster:
    """조기 종료를 사용해서 LightGBM 모델 하나를 학습한다.

    조기 종료용 검증 구간은 학습 구간(날짜 기준)의 마지막 일부이고 그 앞에 purge 간격을 둔다.
    모델은 적합 구간만으로 학습하며, 검증 구간을 포함해서 다시 학습하지 않는다.
    """
    mc = config["model"]
    fit_dates, valid_dates = early_stopping_split(
        pd.DatetimeIndex(train_df["date"].unique()),
        mc["early_stopping_fraction"],
        config["validation"]["purge_days"],
    )
    fit_df = train_df[train_df["date"].isin(fit_dates)]
    valid_df = train_df[train_df["date"].isin(valid_dates)]
    dtrain = lgb.Dataset(fit_df[feature_cols], label=fit_df[target])
    dvalid = lgb.Dataset(valid_df[feature_cols], label=valid_df[target], reference=dtrain)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=mc["num_boost_round"],
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(mc["early_stopping_rounds"], verbose=False)],
    )
    # 조기 종료가 너무 일찍 멈추면 예측이 거의 상수가 되므로, 최소 반복 횟수를 보장한다.
    # LightGBM 4.7.0은 조기 종료 후 최적 반복까지의 나무만 남기므로(실제 출력으로 확인),
    # 모자라면 같은 적합 구간으로 최소 반복 횟수만큼 조기 종료 없이 다시 학습한다.
    min_rounds = int(mc["min_boost_round"])
    if int(booster.best_iteration) < min_rounds:
        booster = lgb.train(params, dtrain, num_boost_round=min_rounds)
        booster.best_iteration = min_rounds
    return booster


def booster_predict(booster: lgb.Booster, x: pd.DataFrame) -> np.ndarray:
    """조기 종료로 정해진 반복 횟수까지만 써서 예측한다."""
    return np.asarray(booster.predict(x, num_iteration=booster.best_iteration), dtype=float)


def fit_classifiers(
    train_df: pd.DataFrame, feature_cols: list[str], horizon: int, config: dict[str, Any]
) -> list[lgb.Booster]:
    """시드가 다른 LightGBM 분류 모델 여러 개를 학습한다."""
    base_seed = int(config["seed"])
    return [
        fit_booster(
            train_df,
            feature_cols,
            f"label_{horizon}",
            lgbm_params(config, "binary", base_seed + i),
            config,
        )
        for i in range(config["model"]["n_seeds"])
    ]


def predict_proba(boosters: list[lgb.Booster], x: pd.DataFrame) -> np.ndarray:
    """여러 모델의 예측 확률을 평균한다."""
    return np.mean([booster_predict(b, x) for b in boosters], axis=0)


def fit_quantile_models(
    train_df: pd.DataFrame, feature_cols: list[str], horizon: int, config: dict[str, Any]
) -> dict[float, lgb.Booster]:
    """분위수마다 LightGBM 분위수 회귀 모델을 학습한다(타깃: t일 종가 대비 로그 수익률)."""
    seed = int(config["seed"])
    return {
        float(q): fit_booster(
            train_df,
            feature_cols,
            f"fwd_log_return_{horizon}",
            lgbm_params(config, "quantile", seed, alpha=float(q)),
            config,
        )
        for q in config["model"]["quantiles"]
    }


def predict_quantiles(models: dict[float, lgb.Booster], x: pd.DataFrame) -> np.ndarray:
    """분위수 예측(행 × 분위수). 순서가 뒤바뀐 값은 행마다 정렬해서 바로잡는다."""
    raw = np.column_stack([booster_predict(models[q], x) for q in sorted(models)])
    return np.sort(raw, axis=1)


def fit_logistic(
    train_df: pd.DataFrame, feature_cols: list[str], horizon: int, config: dict[str, Any]
) -> Pipeline:
    """로지스틱 회귀 기준 모델. 표준화는 파이프라인 안에서 학습 구간만으로 계산된다."""
    lc = config["model"]["logistic"]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=lc["alpha"], max_iter=lc["max_iter"], random_state=int(config["seed"])),
    )
    model.fit(train_df[feature_cols], train_df[f"label_{horizon}"].astype(int))
    return model


def fit_calibrator(raw_prob: np.ndarray, label: np.ndarray) -> IsotonicRegression:
    """isotonic 확률 보정 모델을 학습한다."""
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(raw_prob, label)
    return calibrator


# --------------------------------------------------------------------------- 워크 포워드


def signal_dates(df: pd.DataFrame, config: dict[str, Any]) -> pd.DatetimeIndex:
    """신호 종목(tickers)의 거래일 달력. 학습 전용 종목이 있어도 분할이 달라지지 않게 한다."""
    return pd.DatetimeIndex(df.loc[df["ticker"].isin(config["tickers"]), "date"].unique())


def make_folds(df: pd.DataFrame, config: dict[str, Any], use_holdout: bool) -> list[Fold]:
    """신호 종목(tickers)의 전체 거래일 달력으로 워크 포워드 분할을 만든다."""
    vc = config["validation"]
    return walk_forward_folds(
        signal_dates(df, config),
        first_test_year=vc["first_test_year"],
        purge_days=vc["purge_days"],
        holdout_days=vc["holdout_days"],
        use_holdout=use_holdout,
    )


def run_walk_forward(
    df: pd.DataFrame, feature_cols: list[str], config: dict[str, Any], folds: list[Fold]
) -> pd.DataFrame:
    """모든 horizon과 분할에 대해 표본 외 예측을 만든다(긴 형식: 행 = 날짜 × 종목 × horizon)."""
    quantiles = [float(q) for q in config["model"]["quantiles"]]
    rank_window = int(config["signal"]["rank_window"])
    calendar = signal_dates(df, config).sort_values()
    # 순위 계산용: 라벨이 없어도 변수만 있으면 예측할 수 있는 신호 종목의 행
    scorable = df[df[feature_cols].notna().all(axis=1) & df["ticker"].isin(config["tickers"])]
    parts: list[pd.DataFrame] = []
    for horizon in config["horizons"]:
        rows = horizon_rows(df, feature_cols, horizon)
        for fold in folds:
            train_df = rows[rows["date"].isin(fold.train_dates)]
            # 평가는 신호 종목에만 한다(학습 전용 종목은 학습에만 사용).
            test_df = rows[rows["date"].isin(fold.test_dates) & rows["ticker"].isin(config["tickers"])]
            if test_df.empty:
                logger.warning("h=%d %s: 테스트 행이 없어서 건너뜁니다.", horizon, fold.name)
                continue
            x_test = test_df[feature_cols]

            logistic = fit_logistic(train_df, feature_cols, horizon, config)
            classifiers = fit_classifiers(train_df, feature_cols, horizon, config)
            quantile_models = fit_quantile_models(train_df, feature_cols, horizon, config)

            out = pd.DataFrame(
                {
                    "date": test_df["date"].to_numpy(),
                    "ticker": test_df["ticker"].to_numpy(),
                    "horizon": horizon,
                    "fold": fold.name,
                    "label": test_df[f"label_{horizon}"].to_numpy(dtype=float),
                    "fwd_log_return": test_df[f"fwd_log_return_{horizon}"].to_numpy(dtype=float),
                    "p_always": 1.0,
                    "p_logit": logistic.predict_proba(x_test)[:, 1],
                    "p_lgbm_raw": predict_proba(classifiers, x_test),
                }
            )
            q_pred = predict_quantiles(quantile_models, x_test)
            for i, q in enumerate(sorted(quantiles)):
                out[quantile_column(q)] = q_pred[:, i]

            # 순위: 같은 모델로 테스트 구간 직전 (rank_window − 1)거래일도 예측해서, 각 날짜의 확률이
            # 최근 rank_window 거래일의 예측 가운데 어디쯤인지 계산한다(그 날짜까지의 변수만 사용).
            lookback_dates = calendar[calendar < fold.test_dates[0]][-(rank_window - 1) :]
            lookback_df = scorable[scorable["date"].isin(lookback_dates)]
            scores = pd.concat(
                [
                    pd.DataFrame(
                        {
                            "date": lookback_df["date"].to_numpy(),
                            "ticker": lookback_df["ticker"].to_numpy(),
                            "p": predict_proba(classifiers, lookback_df[feature_cols]),
                        }
                    ),
                    out[["date", "ticker"]].assign(p=out["p_lgbm_raw"]),
                ],
                ignore_index=True,
            ).pivot(index="date", columns="ticker", values="p").sort_index()
            ranks = pooled_rank(scores, rank_window)
            out["rank"] = [ranks.at[d, t] for d, t in zip(out["date"], out["ticker"])]
            parts.append(out)
            logger.info(
                "h=%d %s: 학습 %d행(%s~%s), 테스트 %d행, 분류 반복 %s",
                horizon,
                fold.name,
                len(train_df),
                train_df["date"].min().date(),
                train_df["date"].max().date(),
                len(test_df),
                [b.best_iteration for b in classifiers],
            )
    oos = pd.concat(parts, ignore_index=True)
    return add_walk_forward_calibration(
        oos, folds, config["model"]["calibration_min_prior_folds"]
    )


def add_walk_forward_calibration(
    oos: pd.DataFrame, folds: list[Fold], min_prior_folds: int = 1
) -> pd.DataFrame:
    """각 분할의 테스트 예측을, 그보다 과거의 표본 외 예측만으로 학습한 isotonic 모델로 보정한다.

    보정에 쓰는 과거 예측은 해당 분할의 학습 날짜에 속하는 것뿐이므로 purge 간격도 지켜진다.
    과거 표본 외 예측이 min_prior_folds개 분할(연도)에 못 미치면 보정하지 않은 확률을 그대로 쓴다.
    """
    oos = oos.copy()
    oos["p_lgbm"] = oos["p_lgbm_raw"]
    for horizon in oos["horizon"].unique():
        in_horizon = oos["horizon"] == horizon
        for fold in folds:
            prior = oos[in_horizon & oos["date"].isin(fold.train_dates)]
            target = in_horizon & (oos["fold"] == fold.name)
            if prior.empty or not target.any():
                continue
            if prior["fold"].nunique() < min_prior_folds:
                continue
            calibrator = fit_calibrator(prior["p_lgbm_raw"].to_numpy(), prior["label"].to_numpy())
            oos.loc[target, "p_lgbm"] = calibrator.predict(oos.loc[target, "p_lgbm_raw"].to_numpy())
    return oos


# --------------------------------------------------------------------------- 지표


def compute_metrics(
    label: np.ndarray, prob: np.ndarray, buy_threshold: float, signal: np.ndarray | None = None
) -> dict[str, float]:
    """정확도, 매수 신호의 정밀도와 표준오차, 신호 개수, AUC, Brier 점수, 기본 비율을 계산한다.

    signal을 주면 그 표본을 매수 신호로 보고, 없으면 확률 ≥ buy_threshold를 매수 신호로 본다.
    """
    label = np.asarray(label, dtype=float)
    prob = np.asarray(prob, dtype=float)
    n = len(label)
    signal = prob >= buy_threshold if signal is None else np.asarray(signal, dtype=bool)
    n_signals = int(signal.sum())
    precision = float(label[signal].mean()) if n_signals > 0 else float("nan")
    precision_se = (
        float(np.sqrt(precision * (1.0 - precision) / n_signals)) if n_signals > 0 else float("nan")
    )
    # 라벨이 한 종류뿐이거나 예측이 상수이면 AUC는 정의되지 않는다.
    if len(np.unique(label)) < 2 or len(np.unique(prob)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(label, prob))
    return {
        "n": float(n),
        "base_rate": float(label.mean()) if n > 0 else float("nan"),
        "accuracy": float(((prob >= ACCURACY_THRESHOLD) == (label == 1.0)).mean()) if n > 0 else float("nan"),
        "n_signals": float(n_signals),
        "precision": precision,
        "precision_se": precision_se,
        "auc": auc,
        "brier": float(np.mean((prob - label) ** 2)) if n > 0 else float("nan"),
    }


def model_metrics(g: pd.DataFrame, prob_col: str, signal_kind: str, config: dict[str, Any]) -> dict[str, float]:
    """한 모델의 지표. signal_kind가 rank이면 순위 상위 buy_top_fraction을 매수 신호로 본다."""
    sc = config["signal"]
    signal = None
    if signal_kind == "rank":
        signal = g["rank"].to_numpy(dtype=float) >= 1.0 - float(sc["buy_top_fraction"])
    return compute_metrics(g["label"].to_numpy(), g[prob_col].to_numpy(), sc["buy_threshold"], signal)


def metrics_table(
    oos: pd.DataFrame, horizon: int, group_col: str | None, config: dict[str, Any]
) -> pd.DataFrame:
    """한 horizon의 지표 표. group_col이 None이면 전체, 아니면 그 열의 값별로 계산한다."""
    data = oos[oos["horizon"] == horizon]
    groups: list[tuple[str, pd.DataFrame]]
    if group_col is None:
        groups = [("전체", data)]
    else:
        groups = [(str(k), g) for k, g in data.groupby(group_col, sort=True)]
    rows: list[dict[str, Any]] = []
    for name, g in groups:
        for model_name, col, signal_kind in MODEL_COLUMNS:
            rows.append({"group": name, "model": model_name, **model_metrics(g, col, signal_kind, config)})
    return pd.DataFrame(rows)


def quantile_coverage(oos: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """분위수 예측의 표본 외 적중 비율(실제 수익률이 각 분위수 이하인 비율)을 계산한다."""
    quantiles = sorted(float(q) for q in config["model"]["quantiles"])
    rows: list[dict[str, Any]] = []
    for horizon, g in oos.groupby("horizon", sort=True):
        actual = g["fwd_log_return"].to_numpy()
        row: dict[str, Any] = {"horizon": int(horizon), "n": len(g)}
        for q in quantiles:
            row[quantile_column(q)] = float((actual <= g[quantile_column(q)].to_numpy()).mean())
        row["inside_80"] = float(
            ((actual >= g[quantile_column(quantiles[0])]) & (actual <= g[quantile_column(quantiles[-1])])).mean()
        )
        row["inside_50"] = float(
            ((actual >= g[quantile_column(quantiles[1])]) & (actual <= g[quantile_column(quantiles[-2])])).mean()
        )
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 보고서


def _fmt(value: float, kind: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    if kind == "int":
        return f"{int(value):,}"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    return f"{value:.4f}"


def metrics_markdown(table: pd.DataFrame, group_label: str | None) -> str:
    """지표 표를 마크다운 표로 바꾼다."""
    header = ["모델", "표본 수", "기본 비율", "정확도", "매수 신호 수", "정밀도", "정밀도 표준오차", "AUC", "Brier"]
    if group_label is not None:
        header = [group_label] + header
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in table.iterrows():
        cells = [
            r["model"],
            _fmt(r["n"], "int"),
            _fmt(r["base_rate"], "pct"),
            _fmt(r["accuracy"], "pct"),
            _fmt(r["n_signals"], "int"),
            _fmt(r["precision"], "pct"),
            _fmt(r["precision_se"], "pct"),
            _fmt(r["auc"], "num"),
            _fmt(r["brier"], "num"),
        ]
        if group_label is not None:
            cells = [r["group"]] + cells
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def coverage_markdown(coverage: pd.DataFrame, config: dict[str, Any]) -> str:
    """분위수 적중 비율 표를 마크다운 표로 바꾼다."""
    quantiles = sorted(float(q) for q in config["model"]["quantiles"])
    header = ["horizon", "표본 수"] + [f"분위수 {q:g} 이하" for q in quantiles] + ["80% 범위 안", "50% 범위 안"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in coverage.iterrows():
        cells = [f"{int(r['horizon'])}일", _fmt(r["n"], "int")]
        cells += [_fmt(r[quantile_column(q)], "pct") for q in quantiles]
        cells += [_fmt(r["inside_80"], "pct"), _fmt(r["inside_50"], "pct")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(
    oos: pd.DataFrame,
    folds: list[Fold],
    feature_cols: list[str],
    config: dict[str, Any],
    use_holdout: bool,
    run_date: str,
    model_dir: Path,
) -> str:
    """검증 보고서(마크다운) 본문을 만든다."""
    threshold = config["signal"]["buy_threshold"]
    lc = config["label"]
    wf = oos[oos["fold"] != HOLDOUT_FOLD_NAME]
    lines: list[str] = [
        f"# 워크 포워드 검증 보고서 ({run_date})",
        "",
        "## 설정",
        f"- 실험: {config.get('experiment') or '기본 설정'}",
        f"- 평가 종목: {', '.join(config['tickers'])}",
        f"- 학습 종목: 평가 종목 + 학습 전용 {len(config.get('train_tickers', []))}개"
        f"{' (' + ', '.join(config['train_tickers']) + ')' if config.get('train_tickers') else ''}"
        " (모든 종목을 합쳐서 학습)",
        f"- 최소 반복 횟수: {config['model']['min_boost_round']}",
        f"- 라벨: mode={lc['mode']}, vol_window={lc['vol_window']}, tp_mult={lc['tp_mult']}, "
        f"sl_mult={lc['sl_mult']}, 편도 비용={config['cost_per_side']}",
        f"- 변수 {len(feature_cols)}개, 시드 {config['model']['n_seeds']}개 평균, 기본 시드 {config['seed']}",
        f"- 매수 신호 기준: 확률 ≥ {threshold} / 정확도 기준: 확률 ≥ {ACCURACY_THRESHOLD}",
        f"- 워크 포워드: {folds[0].name}년부터 1년 단위, purge {config['validation']['purge_days']}거래일, "
        f"최종 확인 구간 {config['validation']['holdout_days']}거래일",
        f"- 최종 확인 구간 사용 여부: {'사용함(--use-holdout)' if use_holdout else '사용하지 않음'}",
        f"- 표본 외 예측 기간: {wf['date'].min().date()} ~ {wf['date'].max().date()}",
        f"- 저장된 모델: `{model_dir.as_posix()}`",
        "",
        "## 분할",
        "| 분할 | 학습 구간 | 학습 거래일 수 | 테스트 구간 | 테스트 거래일 수 |",
        "|---|---|---|---|---|",
    ]
    for fold in folds:
        lines.append(
            f"| {fold.name} | {fold.train_dates[0].date()} ~ {fold.train_dates[-1].date()} | "
            f"{len(fold.train_dates):,} | {fold.test_dates[0].date()} ~ {fold.test_dates[-1].date()} | "
            f"{len(fold.test_dates):,} |"
        )
    lines += [
        "",
        "## 읽는 방법",
        "- 기본 비율: 라벨 1의 비율. '항상 매수'의 정확도와 정밀도는 기본 비율과 같습니다.",
        "- 정밀도: 매수 신호(확률 ≥ 기준값)가 나온 표본 가운데 라벨이 1인 비율.",
        "- 정밀도 표준오차: √(p(1−p)/n). 보유 기간이 겹치는 표본끼리는 서로 독립이 아니므로 "
        "실제 불확실성은 이 값보다 큽니다.",
        "- LightGBM(보정 후): 각 테스트 연도보다 과거의 표본 외 예측만으로 isotonic 보정을 학습해서 "
        f"적용한 확률. 과거 표본 외 예측이 {config['model']['calibration_min_prior_folds']}개 연도에 "
        "못 미치는 초기 연도는 보정 전 확률과 같습니다.",
        f"- LightGBM(순위 신호): 확률의 크기 대신, 같은 모델이 최근 {config['signal']['rank_window']}거래일 동안 "
        f"모든 평가 종목에 낸 예측 가운데 상위 {config['signal']['buy_top_fraction']:.0%} 이내인 표본을 매수 신호로 "
        "본 것입니다. 정확도·AUC·Brier는 보정 전 확률과 같습니다.",
        f"- 현재 신호 방식(signal.mode): {config['signal']['mode']}",
        "- '–'는 계산할 수 없는 값입니다(신호가 0개이거나 예측이 상수인 경우).",
        "",
    ]
    horizons = sorted(config["horizons"], key=lambda h: (h != config["primary_horizon"], h))
    for horizon in horizons:
        primary = " (primary_horizon)" if horizon == config["primary_horizon"] else ""
        lines += [f"## 보유 기간 {horizon}일{primary}", "", "### 전체", ""]
        lines += [metrics_markdown(metrics_table(wf, horizon, None, config), None), ""]
        lines += ["### 종목별", ""]
        lines += [metrics_markdown(metrics_table(wf, horizon, "ticker", config), "종목"), ""]
        lines += ["### 연도별", ""]
        lines += [metrics_markdown(metrics_table(wf, horizon, "fold", config), "연도"), ""]
        if use_holdout:
            holdout = oos[oos["fold"] == HOLDOUT_FOLD_NAME]
            lines += ["### 최종 확인 구간", ""]
            lines += [metrics_markdown(metrics_table(holdout, horizon, None, config), None), ""]
    lines += [
        "## 예상 범위(분위수 회귀)의 표본 외 적중 비율",
        "",
        "실제 로그 수익률이 예측 분위수 이하인 비율입니다. 분위수 값과 가까울수록 좋습니다.",
        "",
        coverage_markdown(quantile_coverage(wf, config), config),
        "",
    ]
    return "\n".join(lines)


def active_signal_metrics(oos: pd.DataFrame, config: dict[str, Any]) -> dict[str, float]:
    """현재 신호 방식(signal.mode)의 매수 신호를 primary_horizon의 표본 외 예측으로 평가한다.

    일일 모니터링이 실제 적중률과 비교할 기준 정밀도로 쓴다(최종 확인 구간은 제외).
    """
    g = oos[(oos["fold"] != HOLDOUT_FOLD_NAME) & (oos["horizon"] == config["primary_horizon"])]
    if config["signal"]["mode"] == "rank":
        return model_metrics(g, "p_lgbm_raw", "rank", config)
    return model_metrics(g, "p_lgbm", "threshold", config)


def append_experiment(
    oos: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
    use_holdout: bool,
    run_date: str,
    report_path: Path,
    data_hash: str = "",
) -> Path:
    """reports/experiments.csv에 이번 실험을 한 행으로 추가한다."""
    lc = config["label"]
    horizon = config["primary_horizon"]
    threshold = config["signal"]["buy_threshold"]
    wf = oos[(oos["fold"] != HOLDOUT_FOLD_NAME) & (oos["horizon"] == horizon)]
    row: dict[str, Any] = {
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "model_version": run_date,
        "experiment": config.get("experiment") or "baseline",
        "use_holdout": use_holdout,
        "tickers": " ".join(config["tickers"]),
        "n_train_tickers": len(model_tickers(config)),
        "min_boost_round": config["model"]["min_boost_round"],
        "calibration_min_prior_folds": config["model"]["calibration_min_prior_folds"],
        "label": f"{lc['mode']} vol={lc['vol_window']} tp={lc['tp_mult']} sl={lc['sl_mult']}",
        "cost_per_side": config["cost_per_side"],
        "n_features": len(feature_cols),
        "n_seeds": config["model"]["n_seeds"],
        "lgbm_params": json.dumps(config["model"]["lgbm_params"], sort_keys=True),
        "horizon": horizon,
        "buy_threshold": threshold,
        "oos_start": wf["date"].min().date().isoformat(),
        "oos_end": wf["date"].max().date().isoformat(),
    }
    for key, col in (("logit", "p_logit"), ("lgbm_raw", "p_lgbm_raw"), ("lgbm", "p_lgbm")):
        m = compute_metrics(wf["label"].to_numpy(), wf[col].to_numpy(), threshold)
        if key == "logit":
            row["n"] = int(m["n"])
            row["base_rate"] = round(m["base_rate"], 6)
        for name in ("accuracy", "n_signals", "precision", "precision_se", "auc", "brier"):
            row[f"{key}_{name}"] = round(m[name], 6)
    rank = model_metrics(wf, "p_lgbm_raw", "rank", config)
    row["signal_mode"] = config["signal"]["mode"]
    row["buy_top_fraction"] = config["signal"]["buy_top_fraction"]
    for name in ("n_signals", "precision", "precision_se"):
        row[f"lgbm_rank_{name}"] = round(rank[name], 6)
    row["data_hash"] = data_hash
    row["report"] = report_path.name
    path = report_path.parent / "experiments.csv"
    table = pd.DataFrame([row])
    if path.exists():
        # 열 구성이 바뀌어도 이전 행이 깨지지 않도록 읽어서 합친 뒤 다시 쓴다.
        table = pd.concat([pd.read_csv(path), table], ignore_index=True)
    table.to_csv(path, index=False, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- 최종 모델


def train_final_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    oos: pd.DataFrame,
    config: dict[str, Any],
    use_holdout: bool,
    model_dir: Path,
    data_hash: str = "",
) -> None:
    """실사용 모델을 학습해서 models/{학습일}/에 저장한다.

    use_holdout=False이면 학습 데이터에서 최종 확인 구간(과 그 앞의 purge 간격)을 뺀다.
    보정 모델은 워크 포워드의 표본 외 예측 전체로 학습한다.
    """
    vc = config["validation"]
    all_dates = signal_dates(df, config)
    if use_holdout:
        train_dates = all_dates
    else:
        train_dates, _ = split_holdout(all_dates, vc["holdout_days"], vc["purge_days"])
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "use_holdout": use_holdout,
        "data_hash": data_hash,
        # 일일 모니터링의 기준: 워크 포워드 표본 외 예측에서 현재 신호 방식의 매수 신호 정밀도
        "reference": {
            "signal_mode": config["signal"]["mode"],
            "horizon": config["primary_horizon"],
            **{
                k: active_signal_metrics(oos, config)[k]
                for k in ("precision", "precision_se", "n_signals", "base_rate")
            },
        },
        "features": feature_cols,
        "config": config,
        "versions": {
            "lightgbm": lgb.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "horizons": {},
    }
    for horizon in config["horizons"]:
        rows = horizon_rows(df, feature_cols, horizon)
        train_df = rows[rows["date"].isin(train_dates)]
        classifiers = fit_classifiers(train_df, feature_cols, horizon, config)
        quantile_models = fit_quantile_models(train_df, feature_cols, horizon, config)
        oos_h = oos[oos["horizon"] == horizon]
        calibrator = fit_calibrator(oos_h["p_lgbm_raw"].to_numpy(), oos_h["label"].to_numpy())
        joblib.dump(
            {
                "horizon": horizon,
                "features": feature_cols,
                "classifiers": classifiers,
                "calibrator": calibrator,
                "quantile_models": quantile_models,
            },
            model_dir / f"model_h{horizon}.joblib",
        )
        metadata["horizons"][str(horizon)] = {
            "train_rows": len(train_df),
            "train_start": train_df["date"].min().date().isoformat(),
            "train_end": train_df["date"].max().date().isoformat(),
            "classifier_best_iterations": [b.best_iteration for b in classifiers],
            "quantile_best_iterations": {str(q): m.best_iteration for q, m in quantile_models.items()},
            "calibration_rows": len(oos_h),
        }
        logger.info(
            "최종 모델 h=%d: 학습 %d행(%s~%s)",
            horizon, len(train_df), train_df["date"].min().date(), train_df["date"].max().date(),
        )
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- 실행


def run(config: dict[str, Any], use_holdout: bool = False, run_date: str | None = None) -> Path:
    """워크 포워드 검증 → 보고서 → 최종 모델 저장까지 실행하고 보고서 경로를 반환한다."""
    run_date = run_date or date.today().isoformat()
    df, feature_cols = load_dataset(config)
    data_hash = data_fingerprint(df)
    folds = make_folds(df, config, use_holdout)
    logger.info("워크 포워드 분할 %d개: %s (데이터 지문 %s)", len(folds), [f.name for f in folds], data_hash)

    suffix = output_suffix(config)
    oos = run_walk_forward(df, feature_cols, config, folds)
    processed = resolve_path(config["paths"]["processed_dir"])
    oos.to_parquet(processed / f"oos_predictions{suffix}.parquet", index=False)

    # 실험은 검증 결과만 남기고, 실사용 모델(models/{학습일}/)은 기본 설정으로만 저장한다.
    relative_model_dir = Path(config["paths"]["models_dir"]) / run_date
    if config.get("experiment"):
        relative_model_dir = Path("(실험이므로 저장하지 않음)")
    else:
        train_final_models(
            df, feature_cols, oos, config, use_holdout,
            resolve_path(relative_model_dir.as_posix()), data_hash,
        )

    reports_dir = resolve_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"validation_{run_date}{suffix}.md"
    report_path.write_text(
        build_report(oos, folds, feature_cols, config, use_holdout, run_date, relative_model_dir),
        encoding="utf-8",
    )
    append_experiment(oos, feature_cols, config, use_holdout, run_date, report_path, data_hash)
    logger.info("검증 보고서 저장: %s", report_path)
    return report_path


def main() -> None:
    """명령행 진입점: python -m src.train [--use-holdout]"""
    parser = argparse.ArgumentParser(description="워크 포워드 검증과 모델 학습")
    parser.add_argument(
        "--use-holdout",
        action="store_true",
        help="최종 확인 구간(가장 최근 거래일들)을 평가와 최종 학습에 사용합니다.",
    )
    add_experiment_argument(parser)
    args = parser.parse_args()
    setup_logging()
    run(load_config(experiment=args.experiment), use_holdout=args.use_holdout)


if __name__ == "__main__":
    main()
