"""라벨(트리플 배리어) 테스트: 손으로 계산할 수 있는 작은 가격 시계열을 사용한다.

공통 설정(fixed 모드): 진입가 100 → 목표가 105(+5%), 손절가 97(−3%), horizon 3일,
편도 비용 0.0015(왕복 0.003). 0번 행이 신호일 t이고 1~3번 행이 보유 기간이다.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.labels import compute_labels
from tests.conftest import make_ohlcv

H = 3
FLAT = (100.0, 101.0, 99.0, 100.0)  # 어느 배리어에도 닿지 않는 날


@pytest.fixture()
def fixed_config(config: dict[str, Any]) -> dict[str, Any]:
    config["label"].update({"mode": "fixed", "fixed_tp": 0.05, "fixed_sl": 0.03})
    config["horizons"] = [H]
    config["cost_per_side"] = 0.0015
    return config


def first_row(rows: list[tuple[float, float, float, float]], cfg: dict[str, Any]) -> pd.Series:
    """t=0 행의 라벨 결과를 반환한다."""
    return compute_labels(make_ohlcv(rows), cfg).iloc[0]


def test_take_profit(fixed_config: dict[str, Any]) -> None:
    rows = [FLAT, FLAT, (100.0, 106.0, 99.5, 104.0), FLAT]
    r = first_row(rows, fixed_config)
    assert r["entry_price"] == 100.0
    assert r[f"tp_price_{H}"] == pytest.approx(105.0)
    assert r[f"sl_price_{H}"] == pytest.approx(97.0)
    assert r[f"label_{H}"] == 1.0
    assert r[f"exit_reason_{H}"] == "tp"
    assert r[f"holding_days_{H}"] == 2
    assert r[f"exit_date_{H}"] == pd.Timestamp("2024-01-03")
    assert r[f"realized_return_{H}"] == pytest.approx(0.05 - 0.003)


def test_stop_loss(fixed_config: dict[str, Any]) -> None:
    rows = [FLAT, FLAT, (100.0, 101.0, 96.0, 98.0), (98.0, 110.0, 98.0, 110.0)]
    r = first_row(rows, fixed_config)
    assert r[f"label_{H}"] == 0.0
    assert r[f"exit_reason_{H}"] == "sl"
    assert r[f"holding_days_{H}"] == 2
    assert r[f"realized_return_{H}"] == pytest.approx(-0.03 - 0.003)


def test_time_exit_profit(fixed_config: dict[str, Any]) -> None:
    rows = [FLAT, FLAT, FLAT, (100.0, 103.0, 99.0, 102.0)]
    r = first_row(rows, fixed_config)
    assert r[f"label_{H}"] == 1.0  # 수익률 2% > 왕복 비용 0.3%
    assert r[f"exit_reason_{H}"] == "time"
    assert r[f"holding_days_{H}"] == H
    assert r[f"exit_date_{H}"] == pd.Timestamp("2024-01-04")
    assert r[f"realized_return_{H}"] == pytest.approx(0.02 - 0.003)


def test_time_exit_below_cost_is_loss(fixed_config: dict[str, Any]) -> None:
    # 수익률 0.2%는 양수이지만 왕복 비용 0.3%보다 작으므로 라벨은 0이다.
    rows = [FLAT, FLAT, FLAT, (100.0, 101.0, 99.0, 100.2)]
    r = first_row(rows, fixed_config)
    assert r[f"label_{H}"] == 0.0
    assert r[f"exit_reason_{H}"] == "time"
    assert r[f"realized_return_{H}"] == pytest.approx(0.002 - 0.003)


def test_same_day_both_barriers_is_stop_loss(fixed_config: dict[str, Any]) -> None:
    rows = [FLAT, (100.0, 106.0, 96.0, 104.0), FLAT, FLAT]
    r = first_row(rows, fixed_config)
    assert r[f"label_{H}"] == 0.0
    assert r[f"exit_reason_{H}"] == "sl"
    assert r[f"holding_days_{H}"] == 1
    assert r[f"realized_return_{H}"] == pytest.approx(-0.03 - 0.003)


def test_gap_down_exits_at_open(fixed_config: dict[str, Any]) -> None:
    # 2일째 시가 95가 손절가 97보다 낮게 시작 → 손절가가 아니라 시가 95에 청산
    rows = [FLAT, FLAT, (95.0, 96.0, 94.0, 95.5), FLAT]
    r = first_row(rows, fixed_config)
    assert r[f"label_{H}"] == 0.0
    assert r[f"exit_reason_{H}"] == "sl"
    assert r[f"realized_return_{H}"] == pytest.approx(-0.05 - 0.003)


def test_gap_up_exits_at_open(fixed_config: dict[str, Any]) -> None:
    # 2일째 시가 108이 목표가 105보다 높게 시작 → 시가 108에 청산
    rows = [FLAT, FLAT, (108.0, 109.0, 107.0, 108.5), FLAT]
    r = first_row(rows, fixed_config)
    assert r[f"label_{H}"] == 1.0
    assert r[f"exit_reason_{H}"] == "tp"
    assert r[f"realized_return_{H}"] == pytest.approx(0.08 - 0.003)


def test_recent_rows_have_missing_labels(fixed_config: dict[str, Any]) -> None:
    rows = [FLAT] * 6
    out = compute_labels(make_ohlcv(rows), fixed_config)
    # 6행, h=3 → t=0,1,2만 라벨이 있고 마지막 3행은 결측
    assert out[f"label_{H}"].notna().tolist() == [True, True, True, False, False, False]
    tail = out.iloc[-H:]
    assert tail[f"exit_reason_{H}"].isna().all()
    assert tail[f"exit_date_{H}"].isna().all()
    assert tail[f"realized_return_{H}"].isna().all()
    assert tail[f"fwd_log_return_{H}"].isna().all()


def test_forward_log_return(fixed_config: dict[str, Any]) -> None:
    rows = [(100.0, 101.0, 99.0, 100.0), FLAT, FLAT, (100.0, 103.0, 99.0, 102.0)]
    r = first_row(rows, fixed_config)
    assert r[f"fwd_log_return_{H}"] == pytest.approx(math.log(102.0 / 100.0))


def test_volatility_mode_barriers(config: dict[str, Any]) -> None:
    # vol_window=2: t=2에서 σ는 두 로그 수익률 ln(1.1), ln(0.9)의 표본 표준편차
    config["label"].update({"mode": "volatility", "vol_window": 2, "tp_mult": 1.0, "sl_mult": 0.6})
    config["horizons"] = [4]
    rows = [
        (100.0, 100.0, 100.0, 100.0),
        (110.0, 110.0, 110.0, 110.0),
        (99.0, 99.0, 99.0, 99.0),
        (100.0, 100.5, 99.5, 100.0),  # t+1: 진입가 100
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.5, 99.5, 100.0),
    ]
    out = compute_labels(make_ohlcv(rows), config)
    r = out.iloc[2]
    r1, r2 = math.log(1.1), math.log(0.9)
    sigma = abs(r1 - r2) / math.sqrt(2.0)
    assert r["sigma"] == pytest.approx(sigma)
    assert r["tp_price_4"] == pytest.approx(100.0 * (1.0 + 1.0 * sigma * 2.0))
    assert r["sl_price_4"] == pytest.approx(100.0 * (1.0 - 0.6 * sigma * 2.0))
    # 배리어가 넓어서 닿지 않고, 종가 수익률 0 ≤ 왕복 비용 → 기간 만료, 라벨 0
    assert r["exit_reason_4"] == "time"
    assert r["label_4"] == 0.0
    # σ를 계산할 수 없는 초기 행은 라벨이 결측
    assert np.isnan(out.iloc[0]["label_4"])
