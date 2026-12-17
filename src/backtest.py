"""백테스트 모듈.

- 워크 포워드의 표본 외 확률(data/processed/oos_predictions*.parquet)만 사용한다.
- t일 종가로 계산한 신호는 t+1일 시가에 체결하고, 매수·매도에 각각 cost_per_side를 차감한다.
- 자금은 종목별로 같은 비중으로 나누고(종목별 계좌), 투자하지 않은 금액은 현금으로 둔다.
- 가격은 표본 외 예측의 마지막 날짜까지만 사용한다(최종 확인 구간의 가격을 보지 않는다).
  그때까지 남은 포지션은 마지막 날 종가에 청산한다.
- 실적 발표 필터는 과거 일정을 확보할 수 없어서 백테스트에는 적용하지 않는다.

실행: python -m src.backtest [--experiment 이름]
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    add_experiment_argument,
    load_config,
    output_suffix,
    resolve_path,
    setup_logging,
)
from src.features import load_raw
from src.signals import (
    EXIT_END,
    EXIT_REASON_LABELS,
    Position,
    barrier_widths,
    compute_sigma,
    intraday_exit,
    is_buy_signal,
    open_position,
    recommended_horizon,
    regime_ok_series,
    update_at_close,
)

logger = logging.getLogger(__name__)

def prob_variants(config: dict[str, Any]) -> dict[str, str]:
    """비교할 조건의 (이름 → 추천 보유 기간 계산에 쓸 확률 열). 첫 항목이 기본 조건이다.

    threshold 모드는 보정 후·보정 전 확률을 각각 신호 점수로 써서 비교한다.
    rank 모드의 신호 점수는 순위이므로(보정의 영향을 받지 않음) 조건이 하나뿐이다.
    """
    if config["signal"]["mode"] == "rank":
        return {"순위": "p_lgbm"}
    return {"보정 후": "p_lgbm", "보정 전": "p_lgbm_raw"}


def signal_rule_text(config: dict[str, Any]) -> str:
    """보고서에 적을 매수·매도 기준 설명."""
    sc = config["signal"]
    if sc["mode"] == "rank":
        return (
            f"{config['primary_horizon']}일 확률의 순위가 최근 {sc['rank_window']}거래일 예측 가운데 "
            f"상위 {sc['buy_top_fraction']:.0%} 이내이면 매수, 하위 {sc['sell_bottom_fraction']:.0%} 이내이면 매도"
        )
    return (
        f"{config['primary_horizon']}일 확률 ≥ {sc['buy_threshold']}이면 매수, "
        f"확률 ≤ {sc['sell_threshold']}이면 매도"
    )

# 차트 색상(계열마다 고정): 전략, 매수 후 보유, SPY
COLOR_STRATEGY = "#257de0"
COLOR_BUY_HOLD = "#f47230"
COLOR_SPY = "#00b894"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"


@dataclass
class TickerResult:
    """한 종목의 백테스트 결과."""

    trades: list[dict[str, Any]]
    equity: pd.Series       # 종목 계좌의 일별 평가액(시작 1.0)
    in_position: pd.Series  # 일별 보유 여부(종가 기준)
    # 아래는 close_at_end=False일 때 마지막 날 종가 기준의 상태(가상 매매용)
    open_position: Position | None = None
    pending_buy_horizon: int | None = None  # 다음 거래일 시가에 매수할 예정이면 추천 보유 기간


@dataclass
class VariantResult:
    """한 가지 조건(확률 종류 × regime_filter)의 전체 결과."""

    trades: pd.DataFrame
    sleeves: pd.DataFrame   # 날짜 × 종목의 종목 계좌 평가액
    in_position: pd.DataFrame
    portfolio: pd.Series    # 종목 계좌의 평균(동일 비중)


# --------------------------------------------------------------------------- 시뮬레이션


def build_signal_frame(
    oos: pd.DataFrame,
    ticker: str,
    prices: pd.DataFrame,
    regime_ok: pd.Series,
    config: dict[str, Any],
    prob_col: str,
) -> pd.DataFrame:
    """한 종목의 날짜별 신호 입력(horizon별 확률·중앙값, σ, 시장 국면)을 만든다.

    σ와 시장 국면은 각 날짜의 종가까지의 정보로 계산한 값이다.
    """
    data = oos[oos["ticker"] == ticker]
    frame = pd.DataFrame(index=pd.DatetimeIndex(sorted(data["date"].unique()), name="date"))
    for horizon in config["horizons"]:
        h_data = data[data["horizon"] == horizon].set_index("date")
        frame[f"prob_{horizon}"] = h_data[prob_col]
        frame[f"q50_{horizon}"] = h_data["q50"]
    primary = data[data["horizon"] == config["primary_horizon"]].set_index("date")
    # 신호 점수: threshold 모드는 확률, rank 모드는 최근 예측 안에서의 순위
    frame["score"] = primary["rank"] if config["signal"]["mode"] == "rank" else primary[prob_col]
    frame["sigma"] = compute_sigma(prices["close"], config["label"]["vol_window"]).reindex(frame.index)
    frame["regime_ok"] = regime_ok.reindex(frame.index).fillna(True).astype(bool)
    return frame


def simulate_ticker(
    ticker: str,
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    config: dict[str, Any],
    close_at_end: bool = True,
) -> TickerResult:
    """한 종목의 매매를 하루씩 시뮬레이션한다.

    prices: 날짜 인덱스의 일봉(open/high/low/close). 이 구간의 가격만 사용한다.
    signals: 날짜별 신호 입력(score, prob_h, q50_h, sigma, regime_ok, 선택: earnings_blocked).
             가격에는 있지만 신호에는 없는 날짜는 신호가 없는 날이다.
    close_at_end: True이면 남은 포지션을 마지막 날 종가에 청산한다(백테스트).
                  False이면 청산하지 않고 마지막 날 종가 기준의 상태를 함께 반환한다(가상 매매).
    """
    cost = float(config["cost_per_side"])
    horizons = list(config["horizons"])
    signals = signals.reindex(prices.index)
    n = len(prices)
    opens = prices["open"].to_numpy(dtype=float)
    highs = prices["high"].to_numpy(dtype=float)
    lows = prices["low"].to_numpy(dtype=float)
    closes = prices["close"].to_numpy(dtype=float)
    dates = prices.index
    prob_primary = signals["score"].to_numpy(dtype=float)  # 신호 점수(확률 또는 순위)
    sigma = signals["sigma"].to_numpy(dtype=float)
    regime_ok = signals["regime_ok"].astype("boolean").fillna(True).to_numpy(dtype=bool)
    if "earnings_blocked" in signals.columns:
        earnings_blocked = signals["earnings_blocked"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    else:
        earnings_blocked = np.zeros(n, dtype=bool)
    probs = {h: signals[f"prob_{h}"].to_numpy(dtype=float) for h in horizons}
    medians = {h: signals[f"q50_{h}"].to_numpy(dtype=float) for h in horizons}

    cash = 1.0
    shares = 0.0
    position: Position | None = None
    entry_idx = -1
    entry_prob = float("nan")
    pending_buy: tuple[int, float] | None = None  # (추천 보유 기간, 신호일 확률)
    trades: list[dict[str, Any]] = []
    equity = np.empty(n)
    held = np.zeros(n, dtype=bool)

    def close_trade(i: int, price: float, reason: str, holding_days: int) -> None:
        nonlocal cash, shares, position
        assert position is not None
        cash = shares * price * (1.0 - cost)
        trades.append(
            {
                "ticker": ticker,
                "signal_date": position.signal_date,
                "entry_date": position.entry_date,
                "entry_price": position.entry_price,
                "exit_date": dates[i],
                "exit_price": price,
                "exit_reason": reason,
                "horizon": position.horizon,
                "prob": entry_prob,
                "target_price": position.target_price,
                "stop_price": position.stop_price,
                "holding_days": holding_days,
                "net_return": price * (1.0 - cost) / (position.entry_price * (1.0 + cost)) - 1.0,
            }
        )
        shares = 0.0
        position = None

    for i in range(n):
        if position is not None and position.pending_exit is not None:
            # 1. 전날 종가의 매도 신호 → 오늘 시가에 매도
            close_trade(i, opens[i], position.pending_exit, i - entry_idx)
        else:
            if pending_buy is not None:
                # 전날 종가의 매수 신호 → 오늘 시가에 매수(σ는 신호일 기준)
                horizon, entry_prob = pending_buy
                position = open_position(
                    ticker, dates[i - 1], dates[i], opens[i], sigma[i - 1], horizon, config
                )
                shares = cash / (opens[i] * (1.0 + cost))
                cash = 0.0
                entry_idx = i
            if position is not None:
                # 2. 장중 목표가·손절가 확인
                hit = intraday_exit(position, opens[i], highs[i], lows[i])
                if hit is not None:
                    close_trade(i, hit[0], hit[1], i - entry_idx + 1)
        pending_buy = None

        # 3. 종가 기준 판단(다음 거래일 시가에 체결)
        if position is not None:
            update_at_close(position, closes[i], prob_primary[i], config)
        elif (i + 1 < n or not close_at_end) and is_buy_signal(
            prob_primary[i], bool(regime_ok[i]), bool(earnings_blocked[i]), config
        ):
            horizon_choice = recommended_horizon(
                {h: float(probs[h][i]) for h in horizons},
                {h: float(medians[h][i]) for h in horizons},
            )
            if horizon_choice is not None and np.isfinite(sigma[i]):
                tp_width, sl_width = barrier_widths(float(sigma[i]), horizon_choice, config)
                if tp_width > 0 and sl_width > 0:
                    pending_buy = (horizon_choice, float(prob_primary[i]))

        held[i] = position is not None
        equity[i] = shares * closes[i] if position is not None else cash

    open_position_at_end: Position | None = None
    if position is not None:
        if close_at_end:
            # 기간이 끝날 때 남은 포지션은 마지막 날 종가에 청산한다.
            close_trade(n - 1, closes[n - 1], EXIT_END, n - 1 - entry_idx + 1)
            equity[n - 1] = cash
        else:
            open_position_at_end = position

    return TickerResult(
        trades=trades,
        equity=pd.Series(equity, index=dates, name=ticker),
        in_position=pd.Series(held, index=dates, name=ticker),
        open_position=open_position_at_end,
        pending_buy_horizon=pending_buy[0] if (pending_buy is not None and not close_at_end) else None,
    )


def buy_and_hold_equity(prices: pd.DataFrame, cost: float) -> pd.Series:
    """매수 후 보유 전략의 일별 평가액(시작 1.0).

    전략이 처음 진입할 수 있는 날(구간의 둘째 날) 시가에 매수하고, 마지막 날 종가에 매도한다.
    매수와 매도에 각각 비용을 차감한다.
    """
    equity = np.ones(len(prices))
    if len(prices) > 1:
        shares = 1.0 / (prices["open"].iloc[1] * (1.0 + cost))
        equity[1:] = shares * prices["close"].to_numpy(dtype=float)[1:]
        equity[-1] *= 1.0 - cost
    return pd.Series(equity, index=prices.index)


def run_variant(
    oos: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    regime_ok: pd.Series,
    config: dict[str, Any],
    prob_col: str,
    regime_filter: bool,
) -> VariantResult:
    """한 가지 조건으로 모든 종목을 시뮬레이션한다."""
    variant_config = copy.deepcopy(config)
    variant_config["filters"]["regime_filter"] = regime_filter
    results: dict[str, TickerResult] = {}
    for ticker in config["tickers"]:
        signals = build_signal_frame(oos, ticker, prices[ticker], regime_ok, variant_config, prob_col)
        results[ticker] = simulate_ticker(ticker, prices[ticker], signals, variant_config)
    sleeves = pd.DataFrame({t: r.equity for t, r in results.items()}).ffill()
    in_position = pd.DataFrame({t: r.in_position for t, r in results.items()}).fillna(False)
    all_trades = [trade for r in results.values() for trade in r.trades]
    trades = pd.DataFrame(all_trades) if all_trades else pd.DataFrame(
        columns=["ticker", "entry_date", "exit_date", "exit_reason", "holding_days", "net_return"]
    )
    return VariantResult(trades, sleeves, in_position, sleeves.mean(axis=1))


# --------------------------------------------------------------------------- 지표


def equity_metrics(equity: pd.Series, trading_days_per_year: int) -> dict[str, float]:
    """누적 수익률, 연환산 수익률, 최대 낙폭을 계산한다."""
    total = float(equity.iloc[-1] / equity.iloc[0])
    years = (len(equity) - 1) / trading_days_per_year
    drawdown = equity / equity.cummax() - 1.0
    return {
        "cum_return": total - 1.0,
        "cagr": total ** (1.0 / years) - 1.0 if years > 0 and total > 0 else float("nan"),
        "max_drawdown": float(drawdown.min()),
    }


def trade_metrics(trades: pd.DataFrame) -> dict[str, float]:
    """거래 횟수, 승률, 손익비(평균 이익 ÷ 평균 손실), 평균 보유 일수를 계산한다."""
    n = len(trades)
    if n == 0:
        return {"n_trades": 0.0, "win_rate": float("nan"), "payoff": float("nan"),
                "avg_holding": float("nan"), "avg_return": float("nan")}
    returns = trades["net_return"].astype(float)
    wins = returns[returns > 0]
    losses = returns[returns <= 0]
    payoff = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and losses.mean() != 0 else float("nan")
    return {
        "n_trades": float(n),
        "win_rate": float(len(wins) / n),
        "payoff": payoff,
        "avg_holding": float(trades["holding_days"].astype(float).mean()),
        "avg_return": float(returns.mean()),
    }


def exit_reason_shares(trades: pd.DataFrame) -> dict[str, float]:
    """청산 사유별 비율."""
    if len(trades) == 0:
        return {reason: float("nan") for reason in EXIT_REASON_LABELS}
    counts = trades["exit_reason"].value_counts(normalize=True)
    return {reason: float(counts.get(reason, 0.0)) for reason in EXIT_REASON_LABELS}


def to_krw(equity: pd.Series, usdkrw: pd.Series) -> pd.Series:
    """달러 기준 평가액을 원화 기준으로 바꾼다(현금을 포함한 전액을 달러로 보유한다고 가정)."""
    fx = usdkrw.reindex(equity.index.union(usdkrw.index)).ffill().reindex(equity.index)
    return equity * fx / fx.iloc[0]


def yearly_returns(equity: pd.Series) -> pd.Series:
    """연도별 수익률(첫 해는 시작 평가액 대비)."""
    year_end = equity.groupby(equity.index.year).last()
    previous = year_end.shift(1)
    previous.iloc[0] = equity.iloc[0]
    return year_end / previous - 1.0


# --------------------------------------------------------------------------- 보고서


def _pct(value: float, digits: int = 1) -> str:
    return "–" if value is None or np.isnan(value) else f"{value * 100:.{digits}f}%"


def _num(value: float, digits: int = 2) -> str:
    return "–" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def performance_row(name: str, equity: pd.Series, usdkrw: pd.Series, tdpy: int) -> list[str]:
    usd = equity_metrics(equity, tdpy)
    krw = equity_metrics(to_krw(equity, usdkrw), tdpy)
    return [
        name,
        _pct(usd["cum_return"]), _pct(usd["cagr"]), _pct(usd["max_drawdown"]),
        _pct(krw["cum_return"]), _pct(krw["cagr"]), _pct(krw["max_drawdown"]),
    ]


PERFORMANCE_HEADER = [
    "구분", "누적(달러)", "연환산(달러)", "최대 낙폭(달러)", "누적(원화)", "연환산(원화)", "최대 낙폭(원화)",
]


def build_report(
    variants: dict[tuple[str, bool], VariantResult],
    buy_hold: pd.DataFrame,
    spy_equity: pd.Series,
    usdkrw: pd.Series,
    config: dict[str, Any],
    run_date: str,
    chart_name: str,
) -> str:
    """백테스트 보고서(마크다운) 본문을 만든다."""
    tdpy = config["backtest"]["trading_days_per_year"]
    main_filter = bool(config["filters"]["regime_filter"])
    MAIN_PROB_LABEL = next(iter(prob_variants(config)))
    main = variants[(MAIN_PROB_LABEL, main_filter)]
    dates = main.portfolio.index
    buy_hold_portfolio = buy_hold.mean(axis=1)
    lc = config["label"]

    lines: list[str] = [
        f"# 백테스트 보고서 ({run_date})",
        "",
        "## 설정",
        f"- 실험: {config.get('experiment') or '기본 설정'}",
        f"- 종목: {', '.join(config['tickers'])} (종목별 동일 비중, 미투자 금액은 현금)",
        f"- 기간: {dates[0].date()} ~ {dates[-1].date()} ({len(dates):,}거래일, 표본 외 예측만 사용)",
        f"- 신호 방식({config['signal']['mode']}): {signal_rule_text(config)}",
        f"- 목표가·손절가: mode={lc['mode']}, tp_mult={lc['tp_mult']}, sl_mult={lc['sl_mult']} "
        "(추천 보유 기간의 σ√h 기준)",
        f"- 비용: 편도 {config['cost_per_side']} (매수·매도에 각각 차감)",
        f"- 기본 조건: 확률 {MAIN_PROB_LABEL}, regime_filter={'켬' if main_filter else '끔'}",
        "- 실적 발표 필터는 과거 일정이 없어 적용하지 않았습니다.",
        f"- 차트: [{chart_name}]({chart_name})",
        "",
        "## 전체 성과 (기본 조건)",
        "",
        _table(
            PERFORMANCE_HEADER,
            [
                performance_row("전략", main.portfolio, usdkrw, tdpy),
                performance_row("5종목 매수 후 보유(동일 비중)", buy_hold_portfolio, usdkrw, tdpy),
                performance_row("SPY 매수 후 보유", spy_equity, usdkrw, tdpy),
            ],
        ),
        "",
        "원화 기준은 현금을 포함한 전액을 달러로 보유한다고 보고 `KRW=X` 환율을 곱한 값입니다.",
        "",
    ]

    # 거래 통계(전체 + 종목별)
    trade_rows: list[list[str]] = []
    reason_rows: list[list[str]] = []
    groups: list[tuple[str, pd.DataFrame]] = [("전체", main.trades)]
    groups += [(t, main.trades[main.trades["ticker"] == t]) for t in config["tickers"]]
    for name, trades in groups:
        tm = trade_metrics(trades)
        exposure = (
            float(main.in_position.to_numpy().mean()) if name == "전체"
            else float(main.in_position[name].mean())
        )
        trade_rows.append([
            name, f"{int(tm['n_trades']):,}", _pct(tm["win_rate"]), _num(tm["payoff"]),
            _pct(tm["avg_return"], 2), _num(tm["avg_holding"], 1), _pct(exposure),
        ])
        shares = exit_reason_shares(trades)
        reason_rows.append([name] + [_pct(shares[r]) for r in EXIT_REASON_LABELS])
    lines += [
        "## 거래 통계 (기본 조건)",
        "",
        _table(["구분", "거래 횟수", "승률", "손익비", "평균 수익률", "평균 보유 일수", "투자 기간 비율"], trade_rows),
        "",
        "손익비 = 평균 이익 ÷ 평균 손실. 수익률은 비용을 차감한 값입니다.",
        "",
        "### 청산 사유별 비율",
        "",
        _table(["구분"] + list(EXIT_REASON_LABELS.values()), reason_rows),
        "",
    ]

    # 종목별 성과: 전략과 매수 후 보유 비교
    ticker_rows: list[list[str]] = []
    for ticker in config["tickers"]:
        s_usd = equity_metrics(main.sleeves[ticker], tdpy)
        b_usd = equity_metrics(buy_hold[ticker], tdpy)
        s_krw = equity_metrics(to_krw(main.sleeves[ticker], usdkrw), tdpy)
        b_krw = equity_metrics(to_krw(buy_hold[ticker], usdkrw), tdpy)
        ticker_rows.append([
            ticker,
            _pct(s_usd["cum_return"]), _pct(s_usd["cagr"]), _pct(s_usd["max_drawdown"]),
            _pct(b_usd["cum_return"]), _pct(b_usd["cagr"]), _pct(b_usd["max_drawdown"]),
            _pct(s_krw["cum_return"]), _pct(b_krw["cum_return"]),
        ])
    lines += [
        "## 종목별 성과 (기본 조건)",
        "",
        _table(
            ["종목", "전략 누적", "전략 연환산", "전략 최대 낙폭", "보유 누적", "보유 연환산", "보유 최대 낙폭",
             "전략 누적(원화)", "보유 누적(원화)"],
            ticker_rows,
        ),
        "",
        "'보유'는 같은 종목의 매수 후 보유 전략입니다.",
        "",
    ]

    # 연도별 수익률
    yearly = pd.DataFrame({
        "전략": yearly_returns(main.portfolio),
        "보유": yearly_returns(buy_hold_portfolio),
        "SPY": yearly_returns(spy_equity),
    })
    yearly_trades = (
        main.trades.groupby(pd.to_datetime(main.trades["entry_date"]).dt.year).size()
        if len(main.trades) else pd.Series(dtype=int)
    )
    lines += [
        "## 연도별 수익률 (달러 기준, 기본 조건)",
        "",
        _table(
            ["연도", "전략", "5종목 매수 후 보유", "SPY", "전략 진입 횟수"],
            [
                [str(year), _pct(r["전략"]), _pct(r["보유"]), _pct(r["SPY"]), f"{int(yearly_trades.get(year, 0)):,}"]
                for year, r in yearly.iterrows()
            ],
        ),
        "",
    ]

    # regime_filter 켬/끔 × 확률 종류 비교
    compare_rows: list[list[str]] = []
    for (prob_label, regime_filter), result in variants.items():
        usd = equity_metrics(result.portfolio, tdpy)
        krw = equity_metrics(to_krw(result.portfolio, usdkrw), tdpy)
        tm = trade_metrics(result.trades)
        compare_rows.append([
            prob_label, "켬" if regime_filter else "끔",
            _pct(usd["cum_return"]), _pct(usd["cagr"]), _pct(usd["max_drawdown"]), _pct(krw["cum_return"]),
            f"{int(tm['n_trades']):,}", _pct(tm["win_rate"]), _num(tm["payoff"]),
            _num(tm["avg_holding"], 1), _pct(float(result.in_position.to_numpy().mean())),
        ])
    lines += [
        "## regime_filter 켬/끔 비교",
        "",
        "regime_filter를 켜면 SPY 종가가 SMA200보다 낮은 날에는 신규 매수를 보류합니다. "
        "threshold 모드에서는 확률 보정 전·후도 함께 비교합니다.",
        "",
        _table(
            ["신호 점수", "regime_filter", "누적(달러)", "연환산(달러)", "최대 낙폭(달러)", "누적(원화)",
             "거래 횟수", "승률", "손익비", "평균 보유 일수", "투자 기간 비율"],
            compare_rows,
        ),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- 차트


def _add_line(
    fig: go.Figure, series: pd.Series, name: str, color: str, row: int, col: int,
    show_legend: bool, value_format: str,
) -> None:
    fig.add_trace(
        go.Scatter(
            x=series.index, y=series.to_numpy(), mode="lines", name=name, legendgroup=name,
            showlegend=show_legend, line={"color": color, "width": 2},
            hovertemplate=f"{name}: %{{y:{value_format}}}<extra></extra>",
        ),
        row=row, col=col,
    )


def build_chart(
    main: VariantResult,
    buy_hold: pd.DataFrame,
    spy_equity: pd.Series,
    config: dict[str, Any],
    run_date: str,
) -> go.Figure:
    """누적 평가액, 낙폭, 종목별 비교를 한 화면에 그린다(계열 색상은 모든 그림에서 같다)."""
    tickers = list(config["tickers"])
    buy_hold_portfolio = buy_hold.mean(axis=1)
    name_strategy, name_hold, name_spy = "전략", "매수 후 보유", "SPY 매수 후 보유"
    fig = make_subplots(
        rows=3, cols=len(tickers),
        specs=[[{"colspan": len(tickers)}] + [None] * (len(tickers) - 1)] * 2 + [[{}] * len(tickers)],
        subplot_titles=["누적 평가액 (시작 = 1, 로그 축)", "고점 대비 낙폭"] + [f"{t} (시작 = 1, 로그 축)" for t in tickers],
        vertical_spacing=0.09, horizontal_spacing=0.04,
        row_heights=[0.4, 0.25, 0.35],
    )
    top = [(main.portfolio, name_strategy, COLOR_STRATEGY), (buy_hold_portfolio, name_hold, COLOR_BUY_HOLD),
           (spy_equity, name_spy, COLOR_SPY)]
    for series, name, color in top:
        _add_line(fig, series, name, color, 1, 1, True, ".2f")
        _add_line(fig, series / series.cummax() - 1.0, name, color, 2, 1, False, ".1%")
        # 선 끝에 이름과 마지막 값을 직접 표시한다(로그 축이므로 y는 log10 값).
        fig.add_annotation(
            x=series.index[-1], y=float(np.log10(series.iloc[-1])), xref="x", yref="y",
            text=f"{name} {series.iloc[-1]:.2f}", showarrow=False, xanchor="left", xshift=6,
            font={"color": INK_PRIMARY, "size": 12},
        )
    for i, ticker in enumerate(tickers, start=1):
        _add_line(fig, main.sleeves[ticker], name_strategy, COLOR_STRATEGY, 3, i, False, ".2f")
        _add_line(fig, buy_hold[ticker], name_hold, COLOR_BUY_HOLD, 3, i, False, ".2f")
        fig.update_yaxes(type="log", row=3, col=i)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    # 위 두 그림은 같은 가로축 범위를 쓰고, 로그 축은 1·2·5 눈금만 표시한다.
    fig.update_xaxes(matches="x", row=2, col=1)
    fig.update_yaxes(dtick="D2", row=1, col=1)
    fig.update_yaxes(tickvals=[0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50], row=3)
    fig.update_xaxes(showgrid=False, linecolor=AXIS_COLOR, tickfont={"color": INK_SECONDARY})
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, linecolor=AXIS_COLOR, tickfont={"color": INK_SECONDARY})
    experiment = config.get("experiment") or "기본 설정"
    fig.update_layout(
        title={"text": f"백테스트 결과 ({run_date}, {experiment}) — 맨 위의 '매수 후 보유'는 5종목 동일 비중",
               "font": {"color": INK_PRIMARY, "size": 16}},
        font={"family": 'system-ui, -apple-system, "Segoe UI", sans-serif', "color": INK_SECONDARY},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        hovermode="x unified", height=1100,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "font": {"color": INK_SECONDARY}},
        margin={"l": 60, "r": 170, "t": 110, "b": 40},
    )
    return fig


# --------------------------------------------------------------------------- 실행


def load_window_prices(config: dict[str, Any], ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """표본 외 예측 기간(start~end)의 가격만 잘라서 반환한다."""
    prices = load_raw(config, ticker)
    return prices[(prices.index >= start) & (prices.index <= end)]


def append_summary(
    variants: dict[tuple[str, bool], VariantResult],
    buy_hold: pd.DataFrame,
    spy_equity: pd.Series,
    usdkrw: pd.Series,
    config: dict[str, Any],
    run_date: str,
    reports_dir: Path,
) -> Path:
    """reports/backtests.csv에 조건별 요약을 기록한다(같은 날짜·실험의 이전 행은 바꾼다)."""
    tdpy = config["backtest"]["trading_days_per_year"]
    experiment = config.get("experiment") or "baseline"
    rows: list[dict[str, Any]] = []

    def row(name: str, equity: pd.Series, trades: pd.DataFrame | None, exposure: float) -> dict[str, Any]:
        usd = equity_metrics(equity, tdpy)
        krw = equity_metrics(to_krw(equity, usdkrw), tdpy)
        out: dict[str, Any] = {
            "run_date": run_date, "experiment": experiment, "variant": name,
            "cum_return_usd": round(usd["cum_return"], 6), "cagr_usd": round(usd["cagr"], 6),
            "max_drawdown_usd": round(usd["max_drawdown"], 6),
            "cum_return_krw": round(krw["cum_return"], 6), "cagr_krw": round(krw["cagr"], 6),
            "exposure": round(exposure, 6),
        }
        if trades is not None:
            tm = trade_metrics(trades)
            out.update({"n_trades": int(tm["n_trades"]), "win_rate": round(tm["win_rate"], 6),
                        "payoff": round(tm["payoff"], 6), "avg_holding": round(tm["avg_holding"], 4)})
        return out

    main_key = (next(iter(prob_variants(config))), bool(config["filters"]["regime_filter"]))
    for (prob_label, regime_filter), result in variants.items():
        name = f"전략({prob_label}, regime_filter {'켬' if regime_filter else '끔'})"
        out = row(name, result.portfolio, result.trades, float(result.in_position.to_numpy().mean()))
        out["is_main"] = (prob_label, regime_filter) == main_key
        rows.append(out)
    rows.append(row("5종목 매수 후 보유", buy_hold.mean(axis=1), None, 1.0))
    rows.append(row("SPY 매수 후 보유", spy_equity, None, 1.0))

    path = reports_dir / "backtests.csv"
    table = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["run_date"] == run_date) & (old["experiment"] == experiment))]
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(path, index=False, encoding="utf-8")
    return path


def build_summary(
    variants: dict[tuple[str, bool], VariantResult],
    buy_hold: pd.DataFrame,
    spy_equity: pd.Series,
    usdkrw: pd.Series,
    config: dict[str, Any],
    run_date: str,
) -> dict[str, Any]:
    """웹 페이지가 읽을 백테스트 요약(기본 조건의 전체·종목별 지표와 조건 비교)."""
    tdpy = config["backtest"]["trading_days_per_year"]
    main_key = (next(iter(prob_variants(config))), bool(config["filters"]["regime_filter"]))
    main = variants[main_key]

    def perf(equity: pd.Series) -> dict[str, float]:
        usd = equity_metrics(equity, tdpy)
        krw = equity_metrics(to_krw(equity, usdkrw), tdpy)
        return {**usd, "cum_return_krw": krw["cum_return"], "cagr_krw": krw["cagr"]}

    def clean(d: dict[str, Any]) -> dict[str, Any]:
        return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}

    tickers: dict[str, Any] = {}
    for ticker in config["tickers"]:
        trades = main.trades[main.trades["ticker"] == ticker]
        tickers[ticker] = {
            "strategy": clean(perf(main.sleeves[ticker])),
            "buy_hold": clean(perf(buy_hold[ticker])),
            "trades": clean(trade_metrics(trades)),
            "exposure": float(main.in_position[ticker].mean()),
            "exit_reasons": clean(exit_reason_shares(trades)),
        }
    comparison = []
    for (label, regime_filter), result in variants.items():
        comparison.append(
            {
                "score": label,
                "regime_filter": regime_filter,
                "is_main": (label, regime_filter) == main_key,
                **clean(perf(result.portfolio)),
                **clean(trade_metrics(result.trades)),
                "exposure": float(result.in_position.to_numpy().mean()),
            }
        )
    dates = main.portfolio.index
    return {
        "run_date": run_date,
        "experiment": config.get("experiment") or "baseline",
        "start": dates[0].date().isoformat(),
        "end": dates[-1].date().isoformat(),
        "signal_mode": config["signal"]["mode"],
        "rule": signal_rule_text(config),
        "overall": {
            "strategy": {
                **clean(perf(main.portfolio)),
                **clean(trade_metrics(main.trades)),
                "exposure": float(main.in_position.to_numpy().mean()),
            },
            "buy_hold": clean(perf(buy_hold.mean(axis=1))),
            "spy": clean(perf(spy_equity)),
        },
        "tickers": tickers,
        "comparison": comparison,
    }


def run(config: dict[str, Any], run_date: str | None = None) -> Path:
    """백테스트를 실행하고 보고서(md), 차트(html), 거래 내역(csv)을 저장한다."""
    run_date = run_date or date.today().isoformat()
    suffix = output_suffix(config)
    processed = resolve_path(config["paths"]["processed_dir"])
    oos = pd.read_parquet(processed / f"oos_predictions{suffix}.parquet")
    oos = oos[oos["ticker"].isin(config["tickers"])]
    start, end = oos["date"].min(), oos["date"].max()
    logger.info("백테스트 기간: %s ~ %s", start.date(), end.date())

    cost = float(config["cost_per_side"])
    prices = {t: load_window_prices(config, t, start, end) for t in config["tickers"]}
    # 시장 국면은 SPY 전체 이력으로 SMA를 계산하되, 각 날짜의 값은 그 날짜까지의 정보만 쓴다.
    spy_full = load_raw(config, config["benchmark"])
    regime_ok = regime_ok_series(spy_full["close"], config["features"]["market"]["spy_sma_window"])
    spy_window = spy_full[(spy_full.index >= start) & (spy_full.index <= end)]
    usdkrw = load_raw(config, config["market_tickers"]["usdkrw"])["close"]
    usdkrw = usdkrw[usdkrw.index <= end]

    variants: dict[tuple[str, bool], VariantResult] = {}
    for prob_label, prob_col in prob_variants(config).items():
        for regime_filter in (False, True):
            variants[(prob_label, regime_filter)] = run_variant(
                oos, prices, regime_ok, config, prob_col, regime_filter
            )
    main = variants[(next(iter(prob_variants(config))), bool(config["filters"]["regime_filter"]))]
    dates = main.portfolio.index
    buy_hold = pd.DataFrame({t: buy_and_hold_equity(prices[t], cost) for t in config["tickers"]}).ffill()
    spy_equity = buy_and_hold_equity(spy_window, cost).reindex(dates).ffill()

    reports_dir = resolve_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    chart_path = reports_dir / f"backtest_{run_date}{suffix}.html"
    build_chart(main, buy_hold, spy_equity, config, run_date).write_html(
        chart_path, include_plotlyjs="cdn", full_html=True
    )
    main.trades.to_csv(reports_dir / f"backtest_trades_{run_date}{suffix}.csv", index=False, encoding="utf-8")
    report_path = reports_dir / f"backtest_{run_date}{suffix}.md"
    report_path.write_text(
        build_report(variants, buy_hold, spy_equity, usdkrw, config, run_date, chart_path.name),
        encoding="utf-8",
    )
    append_summary(variants, buy_hold, spy_equity, usdkrw, config, run_date, reports_dir)
    with open(reports_dir / f"backtest_summary{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(build_summary(variants, buy_hold, spy_equity, usdkrw, config, run_date), f,
                  ensure_ascii=False, indent=2)
    logger.info("백테스트 보고서 저장: %s", report_path)
    return report_path


def main() -> None:
    """명령행 진입점: python -m src.backtest [--experiment 이름]"""
    parser = argparse.ArgumentParser(description="표본 외 확률로 백테스트")
    add_experiment_argument(parser)
    args = parser.parse_args()
    setup_logging()
    run(load_config(experiment=args.experiment))


if __name__ == "__main__":
    main()
