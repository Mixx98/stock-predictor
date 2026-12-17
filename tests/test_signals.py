"""매매 규칙 테스트."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.signals import (
    Position,
    barrier_widths,
    correlation_warnings,
    intraday_exit,
    is_buy_signal,
    open_position,
    pooled_rank,
    position_size_krw,
    recommended_horizon,
    regime_ok_series,
    signal_levels,
    update_at_close,
)

DAY0 = pd.Timestamp("2024-01-02")
DAY1 = pd.Timestamp("2024-01-03")


def make_position(config: dict[str, Any], horizon: int = 10) -> Position:
    """진입가 100, 목표가 105, 손절가 97(손절 폭 3%)인 포지션."""
    config["label"].update({"mode": "fixed", "fixed_tp": 0.05, "fixed_sl": 0.03})
    return open_position("AAA", DAY0, DAY1, 100.0, float("nan"), horizon, config)


def test_recommended_horizon_picks_highest_probability() -> None:
    assert recommended_horizon({5: 0.55, 10: 0.62, 20: 0.60}, {5: 0.0, 10: 0.0, 20: 0.0}) == 10


def test_recommended_horizon_tie_uses_larger_median() -> None:
    probs = {5: 0.62, 10: 0.62, 20: 0.50}
    assert recommended_horizon(probs, {5: 0.001, 10: 0.004, 20: 0.010}) == 10
    assert recommended_horizon(probs, {5: 0.006, 10: 0.004, 20: 0.010}) == 5


def test_recommended_horizon_ignores_missing() -> None:
    assert recommended_horizon({5: float("nan"), 10: 0.4}, {5: 0.0, 10: 0.0}) == 10
    assert recommended_horizon({5: float("nan")}, {5: 0.0}) is None


def test_barrier_widths(config: dict[str, Any]) -> None:
    config["label"].update({"mode": "volatility", "tp_mult": 1.0, "sl_mult": 0.6})
    tp, sl = barrier_widths(0.02, 4, config)
    assert tp == pytest.approx(0.04)  # 1.0 × 0.02 × √4
    assert sl == pytest.approx(0.024)  # 0.6 × 0.02 × √4
    config["label"].update({"mode": "fixed", "fixed_tp": 0.05, "fixed_sl": 0.03})
    assert barrier_widths(0.02, 4, config) == (0.05, 0.03)


def test_open_position_prices(config: dict[str, Any]) -> None:
    pos = make_position(config)
    assert pos.target_price == pytest.approx(105.0)
    assert pos.stop_price == pytest.approx(97.0)
    assert pos.stop_width == pytest.approx(0.03)


def test_buy_signal_threshold_and_filters(config: dict[str, Any]) -> None:
    config["signal"].update({"mode": "threshold", "buy_threshold": 0.60})
    config["filters"]["regime_filter"] = False
    assert is_buy_signal(0.60, True, False, config)
    assert not is_buy_signal(0.5999, True, False, config)
    assert not is_buy_signal(float("nan"), True, False, config)
    # 실적 발표 임박이면 보류
    assert not is_buy_signal(0.70, True, True, config)
    # regime_filter가 꺼져 있으면 시장 국면과 무관하게 매수
    assert is_buy_signal(0.70, False, False, config)
    config["filters"]["regime_filter"] = True
    assert not is_buy_signal(0.70, False, False, config)
    assert is_buy_signal(0.70, True, False, config)


def test_pooled_rank() -> None:
    wide = pd.DataFrame(
        {"AAA": [0.1, 0.2, 0.9, 0.5], "BBB": [0.3, 0.4, 0.0, 0.5]},
        index=pd.bdate_range("2024-01-01", periods=4),
    )
    rank = pooled_rank(wide, window=2)
    # 첫날: 값 [0.1, 0.3] → 0.1은 (0 + 0.5)/2, 0.3은 (1 + 0.5)/2
    assert rank.iloc[0].tolist() == pytest.approx([0.25, 0.75])
    # 셋째 날: 최근 2일 값 [0.2, 0.4, 0.9, 0.0] → 0.9는 (3 + 0.5)/4, 0.0은 (0 + 0.5)/4
    assert rank.iloc[2].tolist() == pytest.approx([0.875, 0.125])
    # 넷째 날: 값 [0.9, 0.0, 0.5, 0.5] → 같은 값 0.5는 중간 순위 (1 + 0.5 × 2)/4
    assert rank.iloc[3].tolist() == pytest.approx([0.5, 0.5])
    # 미래 값을 바꿔도 과거의 순위는 변하지 않는다.
    changed = wide.copy()
    changed.iloc[3] = [9.0, -9.0]
    pd.testing.assert_frame_equal(rank.iloc[:3], pooled_rank(changed, window=2).iloc[:3])
    # 예측이 모두 같으면 순위는 0.5(신호 없음)
    flat = pooled_rank(pd.DataFrame({"AAA": [0.5] * 3, "BBB": [0.5] * 3}), window=3)
    assert (flat == 0.5).all().all()


def test_signal_levels(config: dict[str, Any]) -> None:
    config["signal"].update({"mode": "threshold", "buy_threshold": 0.6, "sell_threshold": 0.45})
    assert signal_levels(config) == (0.6, 0.45)
    config["signal"].update({"mode": "rank", "buy_top_fraction": 0.1, "sell_bottom_fraction": 0.4})
    assert signal_levels(config) == pytest.approx((0.9, 0.4))


def test_regime_ok_series() -> None:
    close = pd.Series([10.0, 10.0, 10.0, 7.0, 12.0])
    ok = regime_ok_series(close, window=3)
    # 3일 평균: -, -, 10, 9, 9.67 → 넷째 날만 종가가 평균보다 낮다.
    assert ok.tolist() == [True, True, True, False, True]


def test_intraday_exit_cases(config: dict[str, Any]) -> None:
    pos = make_position(config)
    assert intraday_exit(pos, 100.0, 101.0, 99.0) is None
    assert intraday_exit(pos, 100.0, 106.0, 99.0) == (105.0, "tp")
    assert intraday_exit(pos, 100.0, 101.0, 96.0) == (97.0, "sl")
    # 같은 날 둘 다 닿으면 손절
    assert intraday_exit(pos, 100.0, 106.0, 96.0) == (97.0, "sl")
    # 시가가 이미 넘어서 시작하면 시가에 청산
    assert intraday_exit(pos, 95.0, 96.0, 94.0) == (95.0, "sl")
    assert intraday_exit(pos, 108.0, 109.0, 107.0) == (108.0, "tp")


def test_trailing_stop(config: dict[str, Any]) -> None:
    pos = make_position(config)
    assert update_at_close(pos, 100.0, 0.6, config) is None
    assert update_at_close(pos, 104.0, 0.6, config) is None
    assert pos.highest_close == 104.0
    assert pos.trailing_stop_price == pytest.approx(104.0 * 0.97)  # 100.88
    # 종가 100.9는 추적 손절가보다 높으므로 유지, 100.8은 낮으므로 매도 신호
    assert update_at_close(pos, 100.9, 0.6, config) is None
    assert update_at_close(pos, 100.8, 0.6, config) == "trail"
    assert pos.pending_exit == "trail"


def test_time_exit_after_horizon(config: dict[str, Any]) -> None:
    pos = make_position(config, horizon=3)
    assert update_at_close(pos, 100.0, 0.6, config) is None
    assert update_at_close(pos, 100.0, 0.6, config) is None
    assert update_at_close(pos, 100.0, 0.6, config) == "time"
    assert pos.days_held == 3


def test_probability_exit(config: dict[str, Any]) -> None:
    config["signal"].update({"mode": "threshold", "sell_threshold": 0.45})
    pos = make_position(config)
    assert update_at_close(pos, 100.0, 0.46, config) is None
    assert update_at_close(pos, 100.0, float("nan"), config) is None
    assert update_at_close(pos, 100.0, 0.45, config) == "prob"


def test_position_size(config: dict[str, Any]) -> None:
    config["risk"].update({"capital_krw": 10_000_000, "risk_per_trade": 0.01, "max_position_ratio": 0.3})
    # 1,000만 × 1% ÷ 5% = 200만 원
    assert position_size_krw(0.05, config) == pytest.approx(2_000_000)
    # 손절 폭이 1%면 1,000만 원이지만 상한(1,000만 × 0.3 = 300만 원)에 걸린다.
    assert position_size_krw(0.01, config) == pytest.approx(3_000_000)
    assert position_size_krw(0.0, config) == 0.0
    assert position_size_krw(float("nan"), config) == 0.0


def test_correlation_warnings(config: dict[str, Any]) -> None:
    config["correlation"].update({"window": 60, "threshold": 0.7})
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, 100)
    returns = pd.DataFrame(
        {
            "AAA": base,
            "BBB": base + rng.normal(0, 0.001, 100),  # AAA와 거의 같이 움직임
            "CCC": rng.normal(0, 0.01, 100),          # 독립
        }
    )
    warnings = correlation_warnings(returns, ["AAA", "BBB", "CCC"], config)
    assert [(a, b) for a, b, _ in warnings] == [("AAA", "BBB")]
    assert warnings[0][2] > 0.7
    assert correlation_warnings(returns, ["AAA", "CCC"], config) == []
    assert not math.isnan(warnings[0][2])
