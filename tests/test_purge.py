"""purge 간격 검사: 실제 변수·라벨 표에서 학습 행의 라벨이 테스트 구간의 가격을 보지 않는지 확인한다.

test_splits.py는 날짜 분할 자체만 본다. 여기서는 합성 일봉으로 변수와 라벨을 만든 뒤,
행마다 "라벨이 마지막으로 보는 날짜"(종목별로 h번째 뒤 행의 날짜)를 구해서
모든 horizon·모든 분할에서 그 날짜가 테스트 시작일보다 앞인지 검사한다.
조기 종료 분할, 최종 확인 구간, 확률 보정 자료도 같은 방식으로 검사한다.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.features import build_feature_table, feature_columns
from src.labels import build_label_table
from src.splits import Fold, early_stopping_split, split_holdout
from src.train import add_walk_forward_calibration, horizon_rows, make_folds, signal_dates
from tests.conftest import make_random_ohlcv

N_DAYS = 1500


def build_dataset(
    config: dict[str, Any], drop: dict[str, pd.DatetimeIndex] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """합성 일봉으로 train.load_dataset과 같은 형태의 표를 만든다.

    drop: 종목별로 빼 버릴 거래일(거래 정지처럼 달력에 구멍이 난 종목을 흉내 낸다).
    각 horizon에 대해 last_seen_h 열(라벨이 마지막으로 보는 날짜)을 덧붙인다.
    """
    config["tickers"] = ["AAA", "BBB", "CCC"]
    config["train_tickers"] = []
    config["validation"].update({"first_test_year": 2022, "holdout_days": 252, "purge_days": 20})
    stocks = {t: make_random_ohlcv(N_DAYS, seed=i) for i, t in enumerate(config["tickers"])}
    for ticker, dates in (drop or {}).items():
        stocks[ticker] = stocks[ticker].drop(index=dates)
    market = [make_random_ohlcv(N_DAYS, seed=10 + i) for i in range(4)]
    features = build_feature_table(stocks, *market, config)
    labels = build_label_table(stocks, config)
    feature_cols = feature_columns(features)
    df = features.merge(labels, on=["date", "ticker"], how="inner", validate="one_to_one")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    for horizon in config["horizons"]:
        # 라벨은 t+1일부터 t+h일까지(그 종목의 h번째 뒤 행까지)의 가격을 사용한다.
        df[f"last_seen_{horizon}"] = df.groupby("ticker")["date"].shift(-horizon)
    return df, feature_cols


def purge_violations(
    df: pd.DataFrame, feature_cols: list[str], folds: list[Fold], config: dict[str, Any]
) -> list[str]:
    """학습 행의 라벨이 테스트 시작일 이후를 보는 (horizon, 분할) 목록."""
    found: list[str] = []
    for horizon in config["horizons"]:
        rows = horizon_rows(df, feature_cols, horizon)
        for fold in folds:
            train = rows[rows["date"].isin(fold.train_dates)]
            if train[f"last_seen_{horizon}"].max() >= fold.test_dates[0]:
                found.append(f"h={horizon} fold={fold.name}")
    return found


def test_labels_never_see_beyond_their_horizon(config: dict[str, Any]) -> None:
    """검사의 전제: 저장된 청산일이 last_seen 날짜를 넘지 않는다."""
    df, _ = build_dataset(config)
    for horizon in config["horizons"]:
        labelled = df[df[f"label_{horizon}"].notna()]
        assert len(labelled) > 0
        assert labelled[f"last_seen_{horizon}"].notna().all()
        assert (labelled[f"exit_date_{horizon}"] <= labelled[f"last_seen_{horizon}"]).all()
        assert (labelled[f"exit_date_{horizon}"] > labelled["date"]).all()


def test_train_labels_end_before_test_for_every_horizon(config: dict[str, Any]) -> None:
    df, feature_cols = build_dataset(config)
    folds = make_folds(df, config, use_holdout=False)
    assert len(folds) >= 2
    assert purge_violations(df, feature_cols, folds, config) == []
    # 가장 긴 horizon은 purge 간격을 정확히 다 쓴다(여유 0일). 설정이 바뀌어 모자라면 위 검사가 잡는다.
    assert max(config["horizons"]) <= config["validation"]["purge_days"]


def test_early_stopping_fit_labels_end_before_validation(config: dict[str, Any]) -> None:
    df, feature_cols = build_dataset(config)
    purge = config["validation"]["purge_days"]
    fraction = config["model"]["early_stopping_fraction"]
    for horizon in config["horizons"]:
        rows = horizon_rows(df, feature_cols, horizon)
        for fold in make_folds(df, config, use_holdout=False):
            train = rows[rows["date"].isin(fold.train_dates)]
            fit_dates, valid_dates = early_stopping_split(pd.DatetimeIndex(train["date"].unique()), fraction, purge)
            fit = train[train["date"].isin(fit_dates)]
            assert fit[f"last_seen_{horizon}"].max() < valid_dates[0], (horizon, fold.name)


def test_development_labels_end_before_holdout(config: dict[str, Any]) -> None:
    """최종 모델의 학습 행과 워크 포워드의 테스트 행 모두 최종 확인 구간의 가격을 보지 않는다."""
    df, feature_cols = build_dataset(config)
    vc = config["validation"]
    development, holdout = split_holdout(signal_dates(df, config), vc["holdout_days"], vc["purge_days"])
    folds = make_folds(df, config, use_holdout=False)
    for horizon in config["horizons"]:
        rows = horizon_rows(df, feature_cols, horizon)
        assert rows[rows["date"].isin(development)][f"last_seen_{horizon}"].max() < holdout[0]
        for fold in folds:
            test = rows[rows["date"].isin(fold.test_dates)]
            assert test[f"last_seen_{horizon}"].max() < holdout[0], (horizon, fold.name)


def test_calendar_gap_in_one_ticker_is_detected(config: dict[str, Any]) -> None:
    """purge는 날짜 달력 기준, 라벨은 종목별 행 수 기준이다.

    한 종목에 거래일 구멍이 있으면 그 종목의 h번째 뒤 행이 purge 간격을 넘어갈 수 있다.
    이 검사가 그런 경우를 실제로 잡아내는지 확인한다(검사가 항상 통과만 하는 것이 아님을 보인다).
    """
    df, _ = build_dataset(config)
    fold = make_folds(df, config, use_holdout=False)[-1]
    calendar = signal_dates(df, config).sort_values()
    gap = calendar[(calendar > fold.train_dates[-1]) & (calendar < fold.test_dates[0])][:3]
    assert len(gap) == 3

    broken, feature_cols = build_dataset(config, drop={"AAA": gap})
    folds = make_folds(broken, config, use_holdout=False)
    longest = max(config["horizons"])
    assert f"h={longest} fold={fold.name}" in purge_violations(broken, feature_cols, folds, config)


def make_oos(df: pd.DataFrame, feature_cols: list[str], folds: list[Fold], config: dict[str, Any]) -> pd.DataFrame:
    """모델을 학습하지 않고 워크 포워드 표본 외 예측과 같은 형태의 표를 만든다(확률은 난수)."""
    rng = np.random.default_rng(int(config["seed"]))
    parts: list[pd.DataFrame] = []
    for horizon in config["horizons"]:
        rows = horizon_rows(df, feature_cols, horizon)
        for fold in folds:
            test = rows[rows["date"].isin(fold.test_dates)]
            parts.append(
                pd.DataFrame(
                    {
                        "date": test["date"].to_numpy(),
                        "ticker": test["ticker"].to_numpy(),
                        "horizon": horizon,
                        "fold": fold.name,
                        "label": test[f"label_{horizon}"].to_numpy(dtype=float),
                        "last_seen": test[f"last_seen_{horizon}"].to_numpy(),
                        "p_lgbm_raw": rng.uniform(0.2, 0.8, len(test)),
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def test_calibration_data_ends_before_test(config: dict[str, Any]) -> None:
    """보정에 쓰는 과거 표본 외 예측의 라벨도 해당 분할의 테스트 구간을 보지 않는다."""
    df, feature_cols = build_dataset(config)
    folds = make_folds(df, config, use_holdout=False)
    oos = make_oos(df, feature_cols, folds, config)
    checked = 0
    for horizon in config["horizons"]:
        in_horizon = oos[oos["horizon"] == horizon]
        for fold in folds:
            # add_walk_forward_calibration과 같은 기준: 해당 분할의 학습 날짜에 속하는 과거 예측
            prior = in_horizon[in_horizon["date"].isin(fold.train_dates)]
            if prior.empty:
                continue
            assert prior["last_seen"].max() < fold.test_dates[0], (horizon, fold.name)
            assert set(prior["fold"]).isdisjoint({fold.name})
            checked += 1
    assert checked > 0


def test_calibration_ignores_rows_outside_train_dates(config: dict[str, Any]) -> None:
    """각 분할의 보정 결과는 그 분할의 학습 날짜 밖에 있는 라벨을 바꿔도 달라지지 않는다."""
    df, feature_cols = build_dataset(config)
    folds = make_folds(df, config, use_holdout=False)
    oos = make_oos(df, feature_cols, folds, config).drop(columns="last_seen")
    target = folds[-1]
    base = add_walk_forward_calibration(oos, folds, min_prior_folds=1)
    target_rows = base["fold"] == target.name
    assert not np.allclose(base.loc[target_rows, "p_lgbm"], base.loc[target_rows, "p_lgbm_raw"])  # 실제로 보정됨

    # 학습 날짜 밖(purge 간격의 과거 예측과 테스트 구간 자신)의 라벨을 모두 뒤집는다.
    changed = oos.copy()
    outside = ~changed["date"].isin(target.train_dates)
    assert outside.sum() > target_rows.sum()  # purge 간격에 걸린 과거 예측도 포함된다
    changed.loc[outside, "label"] = 1.0 - changed.loc[outside, "label"]
    after = add_walk_forward_calibration(changed, folds, min_prior_folds=1)
    np.testing.assert_allclose(after.loc[target_rows, "p_lgbm"], base.loc[target_rows, "p_lgbm"])

    # 반대로 학습 날짜 안의 라벨을 바꾸면 결과가 달라진다(검사가 의미 있음을 확인).
    inside = oos.copy()
    in_train = inside["date"].isin(target.train_dates)
    inside.loc[in_train, "label"] = 1.0 - inside.loc[in_train, "label"]
    moved = add_walk_forward_calibration(inside, folds, min_prior_folds=1)
    assert not np.allclose(moved.loc[target_rows, "p_lgbm"], base.loc[target_rows, "p_lgbm"])


@pytest.mark.parametrize("purge_days", [5, 10, 19])
def test_too_short_purge_is_detected(config: dict[str, Any], purge_days: int) -> None:
    """purge 간격이 가장 긴 horizon보다 짧으면 검사가 위반을 보고한다."""
    df, feature_cols = build_dataset(config)
    config["validation"]["purge_days"] = purge_days
    folds = make_folds(df, config, use_holdout=False)
    violations = purge_violations(df, feature_cols, folds, config)
    longest = max(config["horizons"])
    assert any(v.startswith(f"h={longest} ") for v in violations)
    assert not any(v.startswith(f"h={min(config['horizons'])} ") for v in violations if purge_days >= min(config["horizons"]))
