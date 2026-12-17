"""매매 규칙 모듈(매수 전용, 종목당 포지션 하나).

백테스트(backtest.py)와 이후의 가상 매매·일일 실행이 같은 규칙을 쓰도록,
하루 단위의 판단을 작은 함수로 나눠 둔다. 모든 판단은 그 날짜까지의 정보만 사용한다.

하루의 처리 순서(포지션을 보유한 경우):
  1. 전날 종가에 매도 신호(추적 손절, 보유 기간 경과, 확률 하락)가 났으면 오늘 시가에 매도
  2. 아니면 장중에 목표가·손절가 도달 여부 확인(같은 날 둘 다 닿으면 손절로 처리)
  3. 청산되지 않았으면 종가에 매도 신호를 다시 계산(다음 거래일 시가에 체결)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

EXIT_TP = "tp"        # 목표가 도달
EXIT_SL = "sl"        # 손절가 도달
EXIT_TRAIL = "trail"  # 추적 손절
EXIT_TIME = "time"    # 추천 보유 기간 경과
EXIT_PROB = "prob"    # 신호 점수(확률 또는 순위)가 매도 기준 이하
EXIT_END = "end"      # 백테스트 기간 종료로 강제 청산

EXIT_REASON_LABELS: dict[str, str] = {
    EXIT_TP: "목표가",
    EXIT_SL: "손절가",
    EXIT_TRAIL: "추적 손절",
    EXIT_TIME: "기간 경과",
    EXIT_PROB: "확률 하락",
    EXIT_END: "기간 종료",
}


@dataclass
class Position:
    """보유 중인 포지션 하나의 상태."""

    ticker: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_price: float
    horizon: int            # 추천 보유 기간(거래일)
    target_price: float
    stop_price: float
    stop_width: float       # 손절 폭(진입가 대비 비율)
    highest_close: float = float("nan")  # 진입 이후 최고 종가
    days_held: int = 0      # 종가 기준 보유 일수(진입일이 1)
    pending_exit: str | None = None  # 다음 거래일 시가에 매도할 사유

    @property
    def trailing_stop_price(self) -> float:
        """추적 손절가: 진입 이후 최고 종가 × (1 − 손절 폭)."""
        return self.highest_close * (1.0 - self.stop_width)


def compute_sigma(close: pd.Series, window: int) -> pd.Series:
    """t일 기준 최근 window일 일간 로그 수익률의 표준편차(라벨의 σ와 같은 정의)."""
    return np.log(close / close.shift(1)).rolling(window).std()


def barrier_widths(sigma: float, horizon: int, config: dict[str, Any]) -> tuple[float, float]:
    """(목표 폭, 손절 폭)을 진입가 대비 비율로 반환한다. 라벨과 같은 식을 쓴다."""
    lc = config["label"]
    if lc["mode"] == "volatility":
        width = sigma * math.sqrt(horizon)
        return lc["tp_mult"] * width, lc["sl_mult"] * width
    if lc["mode"] == "fixed":
        return float(lc["fixed_tp"]), float(lc["fixed_sl"])
    raise ValueError(f"알 수 없는 label.mode: {lc['mode']}")


def recommended_horizon(probs: dict[int, float], medians: dict[int, float]) -> int | None:
    """추천 보유 기간: 확률이 가장 높은 horizon. 확률이 같으면 분위수 중앙값이 더 큰 쪽.

    확률을 알 수 없는 horizon은 제외하고, 하나도 없으면 None을 반환한다.
    """
    candidates = [h for h, p in probs.items() if p is not None and not math.isnan(p)]
    if not candidates:
        return None

    def sort_key(h: int) -> tuple[float, float]:
        median = medians.get(h, float("nan"))
        return probs[h], (median if not math.isnan(median) else float("-inf"))

    return max(sorted(candidates), key=sort_key)


def signal_levels(config: dict[str, Any]) -> tuple[float, float]:
    """신호 점수의 (매수 기준, 매도 기준)을 반환한다.

    threshold 모드의 점수는 primary_horizon의 보정된 확률이고,
    rank 모드의 점수는 최근 예측 안에서의 순위(0~1, 클수록 상위)다.
    """
    sc = config["signal"]
    if sc["mode"] == "threshold":
        return float(sc["buy_threshold"]), float(sc["sell_threshold"])
    if sc["mode"] == "rank":
        return 1.0 - float(sc["buy_top_fraction"]), float(sc["sell_bottom_fraction"])
    raise ValueError(f"알 수 없는 signal.mode: {sc['mode']}")


def pooled_rank(prob_wide: pd.DataFrame, window: int) -> pd.DataFrame:
    """각 날짜의 확률이 최근 window 거래일(그 날짜 포함, 모든 종목)의 확률 가운데 어디쯤인지 계산한다.

    반환값은 0~1의 순위이고 클수록 상위다. 같은 값은 중간 순위로 처리하므로,
    예측이 모두 같은 값이면 순위는 0.5가 되어 매수·매도 신호가 나오지 않는다.
    각 날짜의 순위는 그 날짜까지의 값만 사용한다.
    """
    values = prob_wide.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for i in range(len(values)):
        pool = values[max(0, i - window + 1) : i + 1].ravel()
        pool = np.sort(pool[~np.isnan(pool)])
        if len(pool) == 0:
            continue
        today = values[i]
        below = np.searchsorted(pool, today, side="left")
        below_or_equal = np.searchsorted(pool, today, side="right")
        rank = (below + 0.5 * (below_or_equal - below)) / len(pool)
        out[i] = np.where(np.isnan(today), np.nan, rank)
    return pd.DataFrame(out, index=prob_wide.index, columns=prob_wide.columns)


def is_buy_signal(
    score: float,
    regime_ok: bool,
    earnings_blocked: bool,
    config: dict[str, Any],
) -> bool:
    """보유하지 않은 상태에서 신규 매수 조건을 만족하는지 판단한다.

    score: 신호 점수(signal_levels 참고).
    regime_ok: SPY 종가가 SMA200 이상인지(filters.regime_filter가 true일 때만 사용).
    earnings_blocked: 실적 발표가 earnings_block_days 거래일 이내인지.
    """
    if score is None or math.isnan(score):
        return False
    if score < signal_levels(config)[0]:
        return False
    if earnings_blocked:
        return False
    if config["filters"]["regime_filter"] and not regime_ok:
        return False
    return True


def regime_ok_series(spy_close: pd.Series, window: int) -> pd.Series:
    """날짜별 시장 국면: SPY 종가가 SMA(window)보다 낮으면 False(신규 매수 보류 대상)."""
    sma = spy_close.rolling(window).mean()
    return ~(spy_close < sma)


def open_position(
    ticker: str,
    signal_date: pd.Timestamp,
    entry_date: pd.Timestamp,
    entry_price: float,
    sigma: float,
    horizon: int,
    config: dict[str, Any],
) -> Position:
    """신호 다음 거래일 시가에 진입한 포지션을 만든다(σ는 신호일 기준)."""
    tp_width, sl_width = barrier_widths(sigma, horizon, config)
    return Position(
        ticker=ticker,
        signal_date=signal_date,
        entry_date=entry_date,
        entry_price=entry_price,
        horizon=horizon,
        target_price=entry_price * (1.0 + tp_width),
        stop_price=entry_price * (1.0 - sl_width),
        stop_width=sl_width,
    )


def intraday_exit(
    position: Position, open_: float, high: float, low: float
) -> tuple[float, str] | None:
    """장중 목표가·손절가 도달을 확인해서 (청산가, 사유)를 반환한다. 없으면 None.

    시가가 이미 손절가·목표가를 넘어서 시작하면 그 시가에 청산하고,
    같은 날 둘 다 닿으면 손절가에 먼저 닿은 것으로 처리한다.
    """
    if open_ <= position.stop_price:
        return open_, EXIT_SL
    if open_ >= position.target_price:
        return open_, EXIT_TP
    if low <= position.stop_price:
        return position.stop_price, EXIT_SL
    if high >= position.target_price:
        return position.target_price, EXIT_TP
    return None


def update_at_close(
    position: Position, close: float, score: float, config: dict[str, Any]
) -> str | None:
    """종가 기준으로 포지션 상태를 갱신하고, 다음 시가에 매도할 사유가 있으면 기록한다.

    여러 조건이 동시에 충족되면 추적 손절 → 기간 경과 → 확률 하락 순서로 사유를 정한다
    (어느 경우든 다음 거래일 시가에 매도하므로 체결 결과는 같다).
    """
    position.days_held += 1
    if math.isnan(position.highest_close) or close > position.highest_close:
        position.highest_close = close
    reason: str | None = None
    if close < position.trailing_stop_price:
        reason = EXIT_TRAIL
    elif position.days_held >= position.horizon:
        reason = EXIT_TIME
    elif score is not None and not math.isnan(score) and score <= signal_levels(config)[1]:
        reason = EXIT_PROB
    position.pending_exit = reason
    return reason


def position_size_krw(stop_width: float, config: dict[str, Any]) -> float:
    """추천 투자 금액(원) = 자본 × 거래당 위험 ÷ 손절 폭. 자본 × 최대 비중을 넘지 않는다."""
    rc = config["risk"]
    cap = rc["capital_krw"] * rc["max_position_ratio"]
    if stop_width is None or math.isnan(stop_width) or stop_width <= 0:
        return 0.0
    return float(min(rc["capital_krw"] * rc["risk_per_trade"] / stop_width, cap))


def correlation_warnings(
    daily_returns: pd.DataFrame, buy_tickers: list[str], config: dict[str, Any]
) -> list[tuple[str, str, float]]:
    """동시에 매수 신호가 나온 종목 쌍 가운데 최근 수익률 상관계수가 기준을 넘는 쌍을 반환한다.

    daily_returns: 날짜 × 종목의 일간 수익률(마지막 행이 신호일). 최근 window일만 사용한다.
    """
    cc = config["correlation"]
    recent = daily_returns[buy_tickers].tail(cc["window"])
    corr = recent.corr()
    warnings: list[tuple[str, str, float]] = []
    for i, a in enumerate(buy_tickers):
        for b in buy_tickers[i + 1 :]:
            value = float(corr.loc[a, b])
            if not math.isnan(value) and value > cc["threshold"]:
                warnings.append((a, b, value))
    return warnings
