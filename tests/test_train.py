"""학습·검증 테스트: 지표 계산, 워크 포워드 보정의 누수 여부, 합성 데이터 전체 실행."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.features import build_feature_table, feature_columns
from src.labels import build_label_table
from src.splits import Fold, split_holdout
from src.train import (
    add_walk_forward_calibration,
    compute_metrics,
    fit_booster,
    lgbm_params,
    make_folds,
    quantile_column,
    run_walk_forward,
)
from tests.conftest import make_random_ohlcv


def test_compute_metrics_by_hand() -> None:
    label = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    prob = np.array([0.9, 0.7, 0.6, 0.4, 0.2])
    m = compute_metrics(label, prob, buy_threshold=0.6)
    assert m["n"] == 5
    assert m["base_rate"] == pytest.approx(0.6)
    # 확률 ≥ 0.5 → 예측 [1,1,1,0,0], 정답 [1,0,1,0,1] → 3/5
    assert m["accuracy"] == pytest.approx(0.6)
    # 확률 ≥ 0.6인 신호 3개 가운데 라벨 1은 2개
    assert m["n_signals"] == 3
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["precision_se"] == pytest.approx(np.sqrt((2 / 3) * (1 / 3) / 3))
    # 양성(0.9, 0.6, 0.2) × 음성(0.7, 0.4) = 6쌍 가운데 양성의 확률이 더 높은 쌍은
    # (0.9, 0.7), (0.9, 0.4), (0.6, 0.4)의 3개
    assert m["auc"] == pytest.approx(3 / 6)
    assert m["brier"] == pytest.approx(np.mean((prob - label) ** 2))


def test_compute_metrics_always_buy() -> None:
    label = np.array([1.0, 0.0, 0.0, 1.0])
    m = compute_metrics(label, np.ones(4), buy_threshold=0.6)
    assert m["accuracy"] == m["precision"] == m["base_rate"] == pytest.approx(0.5)
    assert m["n_signals"] == 4
    assert np.isnan(m["auc"])


def test_compute_metrics_without_signals() -> None:
    m = compute_metrics(np.array([1.0, 0.0]), np.array([0.3, 0.2]), buy_threshold=0.6)
    assert m["n_signals"] == 0
    assert np.isnan(m["precision"]) and np.isnan(m["precision_se"])


def test_walk_forward_calibration_uses_only_past() -> None:
    dates = pd.bdate_range("2020-01-01", periods=300)
    folds = [
        Fold("A", dates[:80], dates[100:200]),
        Fold("B", dates[:180], dates[200:300]),
    ]
    rng = np.random.default_rng(0)
    oos = pd.DataFrame(
        {
            "date": dates[100:300],
            "ticker": "AAA",
            "horizon": 10,
            "fold": ["A"] * 100 + ["B"] * 100,
            "label": rng.integers(0, 2, 200).astype(float),
            "p_lgbm_raw": rng.uniform(0.2, 0.8, 200),
        }
    )
    # 과거 분할이 2개 이상 필요하다고 하면 아무 분할도 보정되지 않는다.
    unchanged = add_walk_forward_calibration(oos, folds, min_prior_folds=2)
    assert np.array_equal(unchanged["p_lgbm"].to_numpy(), unchanged["p_lgbm_raw"].to_numpy())

    base = add_walk_forward_calibration(oos, folds)
    # 첫 분할은 과거 표본 외 예측이 없으므로 보정 전 확률 그대로다.
    first = base[base["fold"] == "A"]
    assert np.array_equal(first["p_lgbm"].to_numpy(), first["p_lgbm_raw"].to_numpy())
    # 둘째 분할은 보정되어 값이 달라진다.
    second = base[base["fold"] == "B"]
    assert not np.allclose(second["p_lgbm"], second["p_lgbm_raw"])

    # 분할 B의 라벨(미래)과 purge 간격 안의 라벨을 뒤집어도 B의 보정 결과는 같아야 한다.
    changed = oos.copy()
    not_in_train_of_b = ~changed["date"].isin(folds[1].train_dates)
    changed.loc[not_in_train_of_b, "label"] = 1.0 - changed.loc[not_in_train_of_b, "label"]
    after = add_walk_forward_calibration(changed, folds)
    assert np.array_equal(base["p_lgbm"].to_numpy(), after["p_lgbm"].to_numpy())


def test_min_boost_round_is_enforced(config: dict[str, Any]) -> None:
    # 라벨이 변수와 무관한 잡음이면 조기 종료가 일찍 멈춘다. 그래도 최소 반복 횟수는 지켜져야 한다.
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=400)
    df = pd.DataFrame(
        {
            "date": np.repeat(dates, 3),
            "x1": rng.normal(size=1200),
            "x2": rng.normal(size=1200),
            "label_10": rng.integers(0, 2, 1200).astype(float),
        }
    )
    config["model"].update({"num_boost_round": 60, "early_stopping_rounds": 5, "min_boost_round": 1})
    config["model"]["lgbm_params"]["min_data_in_leaf"] = 20
    params = lgbm_params(config, "binary", seed=1)
    early = fit_booster(df, ["x1", "x2"], "label_10", params, config)
    assert early.num_trees() < 30  # 이 합성 데이터에서는 조기 종료가 일찍 멈춘다

    config["model"]["min_boost_round"] = 30
    forced = fit_booster(df, ["x1", "x2"], "label_10", params, config)
    assert forced.num_trees() == 30
    assert forced.best_iteration == 30


def test_walk_forward_end_to_end_on_synthetic_data(config: dict[str, Any]) -> None:
    # 작은 합성 데이터로 워크 포워드 전체를 실행한다(속도를 위해 모델을 작게 설정).
    n = 1500
    names = ["AAA", "BBB", "spy", "vix", "tnx", "dxy"]
    frames = {name: make_random_ohlcv(n, seed=i) for i, name in enumerate(names)}
    stocks = {"AAA": frames["AAA"], "BBB": frames["BBB"]}
    features = build_feature_table(
        stocks, frames["spy"], frames["vix"], frames["tnx"], frames["dxy"], config
    )
    labels = build_label_table(stocks, config)
    feature_cols = feature_columns(features)
    df = features.merge(labels, on=["date", "ticker"], validate="one_to_one")

    config["tickers"] = ["AAA", "BBB"]
    config["validation"].update({"first_test_year": 2023, "holdout_days": 252, "purge_days": 20})
    config["model"].update({"n_seeds": 2, "num_boost_round": 30, "early_stopping_rounds": 5})
    config["model"]["lgbm_params"]["min_data_in_leaf"] = 20

    folds = make_folds(df, config, use_holdout=False)
    assert len(folds) >= 2
    oos = run_walk_forward(df, feature_cols, config, folds)

    all_dates = pd.DatetimeIndex(df["date"].unique())
    development, holdout = split_holdout(all_dates, 252, 20)
    # 최종 확인 구간과 그 앞의 purge 간격은 표본 외 예측에 들어가지 않는다.
    assert oos["date"].max() <= development.max()
    assert not oos["date"].isin(holdout).any()
    assert set(oos["horizon"]) == set(config["horizons"])
    assert not oos.duplicated(["date", "ticker", "horizon"]).any()
    for col in ("p_logit", "p_lgbm_raw", "p_lgbm"):
        assert oos[col].between(0.0, 1.0).all()
    assert (oos["p_always"] == 1.0).all()
    # 분위수 예측은 항상 오름차순이다.
    q_cols = [quantile_column(q) for q in sorted(config["model"]["quantiles"])]
    assert (np.diff(oos[q_cols].to_numpy(), axis=1) >= 0).all()
    # 같은 시드로 다시 실행하면 결과가 같다.
    again = run_walk_forward(df, feature_cols, config, folds)
    pd.testing.assert_frame_equal(oos, again)
