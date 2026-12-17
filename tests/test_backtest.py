"""백테스트 테스트: 신호 다음 날 시가 체결, 비용 차감, 필터, 기간 종료 처리."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    buy_and_hold_equity,
    equity_metrics,
    simulate_ticker,
    trade_metrics,
    yearly_returns,
)
from tests.conftest import make_ohlcv

COST = 0.0015
FLAT = (100.0, 100.0, 100.0, 100.0)


@pytest.fixture()
def bt_config(config: dict[str, Any]) -> dict[str, Any]:
    """목표가 +5%, 손절가 −3%, 주 보유 기간 10일인 단순한 설정."""
    config["label"].update({"mode": "fixed", "fixed_tp": 0.05, "fixed_sl": 0.03})
    config["horizons"] = [5, 10, 20]
    config["primary_horizon"] = 10
    config["cost_per_side"] = COST
    config["signal"].update({"mode": "threshold", "buy_threshold": 0.60, "sell_threshold": 0.45})
    config["filters"]["regime_filter"] = False
    return config


def make_signals(index: pd.DatetimeIndex, buy_days: list[int], regime_ok: bool = True) -> pd.DataFrame:
    """buy_days 위치에서만 10일 확률이 0.70이고, 나머지 날은 0.50인 신호."""
    signals = pd.DataFrame(index=index)
    signals["prob_5"] = 0.50
    signals["prob_10"] = 0.50
    signals["prob_20"] = 0.50
    signals.iloc[buy_days, signals.columns.get_loc("prob_10")] = 0.70
    for h in (5, 10, 20):
        signals[f"q50_{h}"] = 0.0
    signals["sigma"] = 0.01
    signals["regime_ok"] = regime_ok
    signals["score"] = signals["prob_10"]  # threshold 모드의 신호 점수는 주 보유 기간의 확률
    return signals


def test_fills_at_next_open_and_deducts_costs(bt_config: dict[str, Any]) -> None:
    rows = [FLAT] * 20
    # 신호일(2번 행)의 종가는 100이지만, 다음 날(3번 행) 시가는 101이다.
    rows[3] = (101.0, 101.5, 100.5, 101.0)
    for i in range(4, 20):
        rows[i] = (101.0, 101.0, 101.0, 101.0)
    prices = make_ohlcv(rows)
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [2]), bt_config)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["signal_date"] == prices.index[2]
    assert trade["entry_date"] == prices.index[3]
    assert trade["entry_price"] == 101.0  # 신호일 종가(100)가 아니라 다음 날 시가
    # 추천 보유 기간 10일: 10번째 보유일(12번 행) 종가에 신호 → 13번 행 시가에 매도
    assert trade["horizon"] == 10
    assert trade["exit_reason"] == "time"
    assert trade["exit_date"] == prices.index[13]
    assert trade["exit_price"] == 101.0
    assert trade["holding_days"] == 10
    # 가격 변화가 없으므로 수익률은 비용만큼 음수다.
    expected = (1.0 - COST) / (1.0 + COST) - 1.0
    assert trade["net_return"] == pytest.approx(expected)
    assert result.equity.iloc[-1] == pytest.approx(1.0 + expected)
    # 신호일까지는 현금 그대로이고, 진입일 종가에는 매수 비용만 반영된다.
    assert result.equity.iloc[2] == 1.0
    assert result.equity.iloc[3] == pytest.approx(1.0 / (1.0 + COST))
    assert result.in_position.tolist() == [False] * 3 + [True] * 10 + [False] * 7


def test_no_signal_means_no_trade(bt_config: dict[str, Any]) -> None:
    prices = make_ohlcv([FLAT] * 10)
    result = simulate_ticker("AAA", prices, make_signals(prices.index, []), bt_config)
    assert result.trades == []
    assert (result.equity == 1.0).all()


def test_take_profit_and_reentry_wait(bt_config: dict[str, Any]) -> None:
    rows = [FLAT] * 10
    rows[4] = (100.0, 106.0, 99.5, 104.0)  # 진입 다음 날 목표가 105 도달
    prices = make_ohlcv(rows)
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [2]), bt_config)
    trade = result.trades[0]
    assert trade["exit_reason"] == "tp"
    assert trade["exit_date"] == prices.index[4]
    assert trade["exit_price"] == pytest.approx(105.0)
    assert trade["holding_days"] == 2
    assert trade["net_return"] == pytest.approx(105.0 * (1 - COST) / (100.0 * (1 + COST)) - 1.0)


def test_probability_drop_sells_at_next_open(bt_config: dict[str, Any]) -> None:
    rows = [FLAT] * 10
    rows[6] = (99.0, 99.5, 98.5, 99.0)
    prices = make_ohlcv(rows)
    signals = make_signals(prices.index, [2])
    signals.iloc[5, signals.columns.get_loc("score")] = 0.40  # 5번 행 종가에 확률 하락
    result = simulate_ticker("AAA", prices, signals, bt_config)
    trade = result.trades[0]
    assert trade["exit_reason"] == "prob"
    assert trade["exit_date"] == prices.index[6]
    assert trade["exit_price"] == 99.0  # 다음 날 시가


def test_regime_filter_blocks_new_buys(bt_config: dict[str, Any]) -> None:
    prices = make_ohlcv([FLAT] * 10)
    signals = make_signals(prices.index, [2], regime_ok=False)
    assert len(simulate_ticker("AAA", prices, signals, bt_config).trades) == 1
    bt_config["filters"]["regime_filter"] = True
    assert simulate_ticker("AAA", prices, signals, bt_config).trades == []


def test_signal_on_last_day_is_not_filled(bt_config: dict[str, Any]) -> None:
    # 마지막 날의 신호는 다음 날 가격이 없으므로 체결하지 않는다.
    prices = make_ohlcv([FLAT] * 5)
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [4]), bt_config)
    assert result.trades == []


def test_open_position_is_closed_at_end(bt_config: dict[str, Any]) -> None:
    prices = make_ohlcv([FLAT] * 6)
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [2]), bt_config)
    trade = result.trades[0]
    assert trade["exit_reason"] == "end"
    assert trade["exit_date"] == prices.index[-1]
    assert result.equity.iloc[-1] == pytest.approx((1.0 - COST) / (1.0 + COST))


def test_keep_open_state_for_paper_trading(bt_config: dict[str, Any]) -> None:
    # close_at_end=False이면 남은 포지션을 청산하지 않고 상태를 돌려준다.
    prices = make_ohlcv([FLAT] * 6)
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [2]), bt_config, close_at_end=False)
    assert result.trades == []
    assert result.open_position is not None
    assert result.open_position.entry_date == prices.index[3]
    assert result.open_position.days_held == 3
    assert result.pending_buy_horizon is None
    # 마지막 날의 매수 신호는 다음 거래일 시가에 매수할 예정으로 남는다.
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [5]), bt_config, close_at_end=False)
    assert result.open_position is None
    assert result.pending_buy_horizon == 10


def test_rank_mode_uses_rank_levels(bt_config: dict[str, Any]) -> None:
    # rank 모드: 점수(순위)가 상위 10% 이내(≥ 0.90)이면 매수, 하위 40% 이내(≤ 0.40)이면 매도
    bt_config["signal"].update({"mode": "rank", "buy_top_fraction": 0.10, "sell_bottom_fraction": 0.40})
    prices = make_ohlcv([FLAT] * 10)
    signals = make_signals(prices.index, [])
    signals["score"] = 0.50
    signals.iloc[2, signals.columns.get_loc("score")] = 0.89
    assert simulate_ticker("AAA", prices, signals, bt_config).trades == []
    signals.iloc[2, signals.columns.get_loc("score")] = 0.95
    signals.iloc[5, signals.columns.get_loc("score")] = 0.40
    trade = simulate_ticker("AAA", prices, signals, bt_config).trades[0]
    assert trade["entry_date"] == prices.index[3]
    assert trade["exit_reason"] == "prob"
    assert trade["exit_date"] == prices.index[6]


def test_only_one_position_per_ticker(bt_config: dict[str, Any]) -> None:
    prices = make_ohlcv([FLAT] * 12)
    # 보유 중에 매수 신호가 계속 나와도 추가로 사지 않는다.
    result = simulate_ticker("AAA", prices, make_signals(prices.index, [2, 3, 4, 5]), bt_config)
    assert len(result.trades) == 1


def test_buy_and_hold_equity() -> None:
    rows = [FLAT, (100.0, 100.0, 100.0, 100.0), (110.0, 110.0, 110.0, 110.0)]
    equity = buy_and_hold_equity(make_ohlcv(rows), COST)
    assert equity.iloc[0] == 1.0
    assert equity.iloc[1] == pytest.approx(1.0 / (1.0 + COST))
    assert equity.iloc[2] == pytest.approx(1.1 * (1.0 - COST) / (1.0 + COST))


def test_equity_and_trade_metrics() -> None:
    index = pd.bdate_range("2024-01-01", periods=253)
    equity = pd.Series(np.linspace(1.0, 1.1, 253), index=index)
    equity.iloc[100] = 0.9  # 직전 고점 대비 낙폭을 만든다
    m = equity_metrics(equity, 252)
    assert m["cum_return"] == pytest.approx(0.1)
    assert m["cagr"] == pytest.approx(0.1)  # 252거래일 = 1년
    assert m["max_drawdown"] == pytest.approx(0.9 / equity.iloc[99] - 1.0)

    trades = pd.DataFrame({"net_return": [0.04, 0.02, -0.01, -0.03], "holding_days": [2, 4, 6, 8]})
    t = trade_metrics(trades)
    assert t["n_trades"] == 4
    assert t["win_rate"] == pytest.approx(0.5)
    assert t["payoff"] == pytest.approx(0.03 / 0.02)  # 평균 이익 3% ÷ 평균 손실 2%
    assert t["avg_holding"] == pytest.approx(5.0)


def test_yearly_returns() -> None:
    index = pd.DatetimeIndex(["2023-01-02", "2023-12-29", "2024-12-31"])
    equity = pd.Series([1.0, 1.2, 1.5], index=index)
    out = yearly_returns(equity)
    assert out.loc[2023] == pytest.approx(0.2)
    assert out.loc[2024] == pytest.approx(0.25)
