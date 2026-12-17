"""변수 테스트: 미래 정보 누수 여부와 금지 변수 여부를 확인한다."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features import build_feature_table, compute_ticker_features, feature_columns
from src.labels import compute_labels
from tests.conftest import make_random_ohlcv

N = 400
CUT = 300  # 이 위치 이후(미래)의 데이터를 바꾼다


def make_inputs() -> dict[str, pd.DataFrame]:
    names = ["AAA", "BBB", "spy", "vix", "tnx", "dxy"]
    return {name: make_random_ohlcv(N, seed=i) for i, name in enumerate(names)}


def build(frames: dict[str, pd.DataFrame], config: dict[str, Any]) -> pd.DataFrame:
    return build_feature_table(
        {"AAA": frames["AAA"], "BBB": frames["BBB"]},
        spy=frames["spy"],
        vix=frames["vix"],
        tnx=frames["tnx"],
        dxy=frames["dxy"],
        config=config,
    )


def perturb_future(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """CUT 이후의 모든 값을 임의로 바꾼다."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    factor = rng.uniform(0.3, 3.0, size=(N - CUT - 1, out.shape[1]))
    out.iloc[CUT + 1 :] = out.iloc[CUT + 1 :].to_numpy() * factor
    return out


def test_no_lookahead_in_features(config: dict[str, Any]) -> None:
    frames = make_inputs()
    base = build(frames, config)
    changed_frames = {k: perturb_future(v, seed=100 + i) for i, (k, v) in enumerate(frames.items())}
    changed = build(changed_frames, config)

    cut_date = frames["AAA"].index[CUT]
    base_past = base[base["date"] <= cut_date].reset_index(drop=True)
    changed_past = changed[changed["date"] <= cut_date].reset_index(drop=True)
    # 미래를 바꿔도 t일까지의 변수는 완전히 같아야 한다.
    pd.testing.assert_frame_equal(base_past, changed_past, check_exact=True)
    # 검사가 의미 있으려면 과거 구간에 실제 값이 있고, 미래 구간은 실제로 달라졌어야 한다.
    assert base_past[feature_columns(base)].notna().all(axis=1).sum() > 0
    base_future = base[base["date"] > cut_date][feature_columns(base)].to_numpy()
    changed_future = changed[changed["date"] > cut_date][feature_columns(base)].to_numpy()
    assert not np.allclose(base_future, changed_future, equal_nan=True)


def test_no_lookahead_in_label_sigma(config: dict[str, Any]) -> None:
    # 라벨 자체는 미래를 쓰지만, 배리어 폭에 쓰는 σ는 t일까지의 정보만 써야 한다.
    df = make_random_ohlcv(N, seed=7)
    base = compute_labels(df, config)["sigma"]
    changed = compute_labels(perturb_future(df, seed=8), config)["sigma"]
    pd.testing.assert_series_equal(base.iloc[: CUT + 1], changed.iloc[: CUT + 1], check_exact=True)


def test_ticker_features_do_not_depend_on_price_level(config: dict[str, Any]) -> None:
    # 가격 수준 자체가 변수에 들어 있지 않다면, 가격을 10배로 바꿔도 변수는 같아야 한다.
    df = make_random_ohlcv(N, seed=3)
    scaled = df.copy()
    scaled[["open", "high", "low", "close"]] *= 10.0
    a = compute_ticker_features(df, config)
    b = compute_ticker_features(scaled, config)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_feature_columns_exclude_keys_and_raw_prices(config: dict[str, Any]) -> None:
    table = build(make_inputs(), config)
    cols = feature_columns(table)
    forbidden = {"date", "ticker", "open", "high", "low", "close", "volume"}
    assert forbidden.isdisjoint(cols)
    assert len(cols) == len(set(cols))
