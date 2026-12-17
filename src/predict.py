"""저장된 모델로 최근 날짜의 확률·분위수·순위·예측 근거를 계산하는 모듈.

모든 값은 각 날짜의 변수(그 날짜 종가까지의 정보)만으로 계산한다.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import resolve_path
from src.signals import pooled_rank
from src.train import predict_proba, predict_quantiles, quantile_column

logger = logging.getLogger(__name__)

TOP_REASONS = 3  # 예측 근거로 보여 줄 변수 개수(명세: 상위 3개)


# --------------------------------------------------------------------------- 모델 불러오기


def latest_model_dir(config: dict[str, Any]) -> Path:
    """models/ 아래에서 가장 최근 학습일의 모델 폴더를 찾는다."""
    root = resolve_path(config["paths"]["models_dir"])
    candidates = sorted(p for p in root.iterdir() if (p / "metadata.json").exists()) if root.exists() else []
    if not candidates:
        raise FileNotFoundError(f"저장된 모델이 없습니다: {root} (먼저 python -m src.train을 실행하세요)")
    return candidates[-1]


def load_models(model_dir: Path) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """모델 폴더에서 horizon별 모델 묶음과 메타데이터를 읽는다."""
    with open(model_dir / "metadata.json", encoding="utf-8") as f:
        metadata: dict[str, Any] = json.load(f)
    bundles: dict[int, dict[str, Any]] = {}
    for horizon in metadata["config"]["horizons"]:
        bundles[int(horizon)] = joblib.load(model_dir / f"model_h{horizon}.joblib")
    return bundles, metadata


# --------------------------------------------------------------------------- 변수 설명


def feature_label(name: str) -> str:
    """변수 이름을 한국어 설명으로 바꾼다."""
    fixed = {
        "macd_hist_pct": "MACD 히스토그램(종가 대비)",
        "bb_pos": "볼린저 밴드 안에서의 위치",
        "atr_pct": "ATR(종가 대비)",
        "vol_ratio": "단기/장기 변동성 비율",
        "volume_ratio": "거래량(20일 평균 대비)",
        "vix": "VIX",
    }
    if name in fixed:
        return fixed[name]
    patterns: list[tuple[str, str]] = [
        (r"^ret_(\d+)$", "{0}일 수익률"),
        (r"^sma_ratio_(\d+)$", "{0}일 이동평균 대비 종가"),
        (r"^rsi_(\d+)$", "RSI({0})"),
        (r"^vol_(\d+)$", "{0}일 변동성"),
        (r"^dist_high_(\d+)$", "{0}일 고점 대비 거리"),
        (r"^dist_low_(\d+)$", "{0}일 저점 대비 거리"),
        (r"^spy_ret_(\d+)$", "SPY {0}일 수익률"),
        (r"^spy_sma_ratio_(\d+)$", "SPY의 {0}일 이동평균 대비 종가"),
        (r"^vix_chg_(\d+)$", "VIX {0}일 변화"),
        (r"^tnx_chg_(\d+)$", "10년 금리 {0}일 변화"),
        (r"^dxy_ret_(\d+)$", "달러 인덱스 {0}일 수익률"),
        (r"^rel_ret_(\d+)$", "SPY 대비 {0}일 초과 수익률"),
    ]
    for pattern, template in patterns:
        match = re.match(pattern, name)
        if match:
            return template.format(*match.groups())
    return name


def format_feature_value(name: str, value: float) -> str:
    """변수 값을 사람이 읽기 쉬운 단위로 표시한다."""
    if value is None or np.isnan(value):
        return "값 없음"
    if name.startswith("rsi_") or name == "vix":
        return f"{value:.1f}"
    if name.startswith("vix_chg_"):
        return f"{value:+.1f}포인트"
    if name.startswith("tnx_chg_"):
        return f"{value:+.2f}%p"
    if name in ("bb_pos",):
        return f"{value:.2f}"
    if name in ("vol_ratio", "volume_ratio"):
        return f"{value:.2f}배"
    if name.startswith("vol_") or name == "atr_pct":
        return f"{value * 100:.2f}%"
    if re.match(r"^(spy_|dxy_|rel_)?ret_\d+$", name):
        # 수익률 변수는 로그 수익률이므로 화면에는 단순 수익률로 바꿔 표시한다.
        return f"{(np.exp(value) - 1.0) * 100:+.1f}%"
    return f"{value * 100:+.1f}%"


def explain_prediction(bundle: dict[str, Any], x_row: pd.DataFrame) -> list[dict[str, Any]]:
    """LightGBM의 pred_contrib으로 변수별 기여도를 구해 영향이 큰 상위 변수를 반환한다.

    기여도는 로그 오즈 단위이고, 시드가 다른 모델들의 평균이다. 양수이면 확률을 높이는 방향이다.
    """
    features: list[str] = bundle["features"]
    contributions = np.mean(
        [
            np.asarray(b.predict(x_row[features], pred_contrib=True, num_iteration=b.best_iteration))[0]
            for b in bundle["classifiers"]
        ],
        axis=0,
    )[:-1]  # 마지막 값은 기준값(절편)
    order = np.argsort(-np.abs(contributions))[:TOP_REASONS]
    reasons: list[dict[str, Any]] = []
    for idx in order:
        name = features[idx]
        value = float(x_row[name].iloc[0])
        contribution = float(contributions[idx])
        if contribution == 0.0:
            continue  # 모델이 사실상 쓰지 않은 변수는 근거로 내세우지 않는다
        direction = "높임" if contribution > 0 else "낮춤"
        reasons.append(
            {
                "feature": name,
                "label": feature_label(name),
                "value": value,
                "value_text": format_feature_value(name, value),
                "contribution": contribution,
                "direction": direction,
                "text": f"{feature_label(name)} {format_feature_value(name, value)} → 확률을 {direction}",
            }
        )
    return reasons


# --------------------------------------------------------------------------- 예측


def predict_recent(
    features: pd.DataFrame,
    bundles: dict[int, dict[str, Any]],
    config: dict[str, Any],
    n_days: int,
) -> pd.DataFrame:
    """신호 종목의 최근 n_days 거래일에 대해 horizon별 확률·분위수와 순위를 계산한다.

    반환: (date, ticker)마다 한 행. 열은 p_raw_h, p_h(보정 후), q10_h … q90_h, rank.
    rank는 primary_horizon의 보정 전 확률이 최근 rank_window 거래일의 예측 가운데 어디쯤인지다.
    """
    primary = int(config["primary_horizon"])
    feature_cols: list[str] = bundles[primary]["features"]
    rows = features[features["ticker"].isin(config["tickers"])]
    rows = rows[rows[feature_cols].notna().all(axis=1)]
    dates = pd.DatetimeIndex(sorted(rows["date"].unique()))[-n_days:]
    rows = rows[rows["date"].isin(dates)].sort_values(["date", "ticker"]).reset_index(drop=True)
    out = rows[["date", "ticker"]].copy()
    x = rows[feature_cols]
    for horizon, bundle in bundles.items():
        raw = predict_proba(bundle["classifiers"], x)
        out[f"p_raw_{horizon}"] = raw
        out[f"p_{horizon}"] = bundle["calibrator"].predict(raw)
        quantiles = sorted(bundle["quantile_models"])
        q_pred = predict_quantiles(bundle["quantile_models"], x)
        for i, q in enumerate(quantiles):
            out[f"{quantile_column(q)}_{horizon}"] = q_pred[:, i]
    wide = out.pivot(index="date", columns="ticker", values=f"p_raw_{primary}").sort_index()
    ranks = pooled_rank(wide, int(config["signal"]["rank_window"]))
    out["rank"] = [ranks.at[d, t] for d, t in zip(out["date"], out["ticker"])]
    return out


def explain_latest(
    features: pd.DataFrame, bundles: dict[int, dict[str, Any]], config: dict[str, Any], data_date: pd.Timestamp
) -> dict[str, list[dict[str, Any]]]:
    """기준일의 종목별 예측 근거(primary_horizon 분류 모델 기준)."""
    bundle = bundles[int(config["primary_horizon"])]
    reasons: dict[str, list[dict[str, Any]]] = {}
    for ticker in config["tickers"]:
        row = features[(features["ticker"] == ticker) & (features["date"] == data_date)]
        if row.empty:
            logger.warning("[%s] 기준일 %s의 변수가 없어 예측 근거를 만들지 못했습니다.", ticker, data_date.date())
            reasons[ticker] = []
            continue
        reasons[ticker] = explain_prediction(bundle, row)
    return reasons

