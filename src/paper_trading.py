"""가상 매매 모듈.

data/predictions.csv에 기록된 날짜별 신호 입력을 처음부터 다시 재생해서 가상 매매 장부를 만든다.
백테스트와 같은 시뮬레이션 함수(backtest.simulate_ticker)를 쓰므로 매매 규칙이 완전히 같고,
장부가 (예측 기록, 가격)만으로 결정되므로 같은 날짜에 여러 번 실행해도 결과가 같다.

수정 가격은 배당이 생길 때마다 과거 값이 바뀌므로, 장부의 과거 가격도 재생할 때마다 같은 비율로
조정될 수 있다(수익률은 유지된다). 그래서 목표가·손절가는 예측 기록의 σ로 매번 다시 계산한다.
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.backtest import TickerResult, buy_and_hold_equity, simulate_ticker
from src.config import resolve_path

logger = logging.getLogger(__name__)

LEDGER_COLUMNS: list[str] = [
    "ticker", "status", "signal_date", "entry_date", "entry_price", "horizon", "target_price",
    "stop_price", "trailing_stop_price", "days_held", "pending_exit", "exit_date", "exit_price",
    "exit_reason", "holding_days", "net_return",
]


def signal_frame_from_predictions(predictions: pd.DataFrame, ticker: str, config: dict[str, Any]) -> pd.DataFrame:
    """예측 기록에서 한 종목의 날짜별 신호 입력을 꺼낸다(simulate_ticker의 입력 형식)."""
    data = predictions[predictions["ticker"] == ticker].set_index("date").sort_index()
    frame = pd.DataFrame(index=data.index)
    frame["score"] = data["score"].astype(float)
    for horizon in config["horizons"]:
        frame[f"prob_{horizon}"] = data[f"p_{horizon}"].astype(float)
        frame[f"q50_{horizon}"] = data[f"q50_{horizon}"].astype(float)
    frame["sigma"] = data["sigma"].astype(float)
    frame["regime_ok"] = data["regime_ok"].astype(bool)
    frame["earnings_blocked"] = data["earnings_blocked"].astype(bool)
    return frame


def replay(
    predictions: pd.DataFrame, prices: dict[str, pd.DataFrame], config: dict[str, Any]
) -> dict[str, TickerResult]:
    """첫 예측 날짜부터 마지막 예측 날짜까지 가상 매매를 재생한다(남은 포지션은 청산하지 않음)."""
    start, end = predictions["date"].min(), predictions["date"].max()
    results: dict[str, TickerResult] = {}
    for ticker in config["tickers"]:
        window = prices[ticker][(prices[ticker].index >= start) & (prices[ticker].index <= end)]
        signals = signal_frame_from_predictions(predictions, ticker, config)
        results[ticker] = simulate_ticker(ticker, window, signals, config, close_at_end=False)
    return results


def build_ledger(results: dict[str, TickerResult]) -> pd.DataFrame:
    """재생 결과로 장부를 만든다: 청산된 거래(closed)와 보유 중인 포지션(open)."""
    rows: list[dict[str, Any]] = []
    for ticker, result in results.items():
        for trade in result.trades:
            rows.append(
                {
                    "ticker": ticker,
                    "status": "closed",
                    "signal_date": trade["signal_date"],
                    "entry_date": trade["entry_date"],
                    "entry_price": trade["entry_price"],
                    "horizon": trade["horizon"],
                    "target_price": trade["target_price"],
                    "stop_price": trade["stop_price"],
                    "exit_date": trade["exit_date"],
                    "exit_price": trade["exit_price"],
                    "exit_reason": trade["exit_reason"],
                    "holding_days": trade["holding_days"],
                    "net_return": trade["net_return"],
                }
            )
        position = result.open_position
        if position is not None:
            rows.append(
                {
                    "ticker": ticker,
                    "status": "open",
                    "signal_date": position.signal_date,
                    "entry_date": position.entry_date,
                    "entry_price": position.entry_price,
                    "horizon": position.horizon,
                    "target_price": position.target_price,
                    "stop_price": position.stop_price,
                    "trailing_stop_price": position.trailing_stop_price,
                    "days_held": position.days_held,
                    "pending_exit": position.pending_exit,
                }
            )
    ledger = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    if not ledger.empty:
        ledger = ledger.sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    return ledger


def build_equity(
    results: dict[str, TickerResult], spy_prices: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """가상 계좌(종목별 동일 비중)와 SPY 매수 후 보유의 일별 평가액(시작 1.0)."""
    sleeves = pd.DataFrame({t: r.equity for t, r in results.items()}).ffill()
    account = sleeves.mean(axis=1)
    spy_window = spy_prices[(spy_prices.index >= account.index[0]) & (spy_prices.index <= account.index[-1])]
    spy = buy_and_hold_equity(spy_window, float(config["cost_per_side"])).reindex(account.index).ffill()
    if len(spy) > 1:
        # 장부가 끝난 것이 아니므로 SPY의 마지막 날 매도 비용은 되돌린다.
        spy.iloc[-1] = spy.iloc[-1] / (1.0 - float(config["cost_per_side"]))
    out = pd.DataFrame({"date": account.index, "account": account.to_numpy(), "spy": spy.fillna(1.0).to_numpy()})
    return out


def update_paper_trading(
    predictions: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    spy_prices: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, TickerResult], pd.DataFrame, pd.DataFrame]:
    """가상 매매를 재생하고 장부와 평가액을 파일로 저장한다."""
    results = replay(predictions, prices, config)
    ledger = build_ledger(results)
    equity = build_equity(results, spy_prices, config)
    ledger_path = resolve_path(config["paths"]["paper_ledger"])
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False, encoding="utf-8")
    equity.to_csv(resolve_path(config["paths"]["paper_equity"]), index=False, encoding="utf-8")
    logger.info(
        "가상 매매 장부 저장: 청산 %d건, 보유 %d건",
        int((ledger["status"] == "closed").sum()), int((ledger["status"] == "open").sum()),
    )
    return results, ledger, equity
