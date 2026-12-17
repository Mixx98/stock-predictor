"""일일 실행 모듈.

순서: 데이터 갱신 → 변수 계산 → 저장된 모델 불러오기 → 확률·분위수 예측 → 신호 계산
      → 가상 매매 장부 갱신 → 성능 모니터링 → 웹 페이지 생성 → 알림(텔레그램, 설정된 경우만)

같은 날짜에 여러 번 실행해도 기록이 중복되지 않는다: 예측 기록은 (날짜, 종목)으로 덮어쓰고,
가상 매매 장부는 예측 기록과 가격으로 매번 처음부터 다시 만든다.
어느 단계에서든 오류가 나면 예외가 그대로 올라가서 0이 아닌 종료 코드로 끝난다.

실행: python -m src.run_daily [--skip-fetch] [--skip-site] [--skip-notify]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from src.config import load_config, resolve_path, setup_logging
from src.features import build_features, feature_columns, load_raw
from src.fetch_data import fetch_all
from src.monitoring import fill_outcomes, performance_check
from src.notify import notify
from src.paper_trading import update_paper_trading
from src.predict import explain_latest, latest_model_dir, load_models, predict_recent
from src.signals import (
    EXIT_REASON_LABELS,
    EXIT_SL,
    EXIT_TP,
    barrier_widths,
    compute_sigma,
    correlation_warnings,
    is_buy_signal,
    position_size_krw,
    recommended_horizon,
    regime_ok_series,
)
from src.train import quantile_column

logger = logging.getLogger(__name__)

DECISION_BUY = "매수"
DECISION_SELL = "매도"
DECISION_HOLD = "유지"

EarningsProvider = Callable[[list[str]], dict[str, date | None]]


# --------------------------------------------------------------------------- 일정


def fetch_earnings_dates(tickers: list[str]) -> dict[str, date | None]:
    """yfinance에서 종목별 다음 실적 발표일을 조회한다.

    yfinance 1.8.0에서 확인: Ticker.calendar는 dict이고 "Earnings Date"는 date의 리스트다.
    조회에 실패한 종목은 결과에서 빼고(호출한 쪽이 경고로 표시), 일정이 없으면 None을 넣는다.
    """
    result: dict[str, date | None] = {}
    for ticker in tickers:
        try:
            calendar = yf.Ticker(ticker).calendar
            dates = [d for d in (calendar or {}).get("Earnings Date", []) if d is not None]
            result[ticker] = min(dates) if dates else None
        except Exception as exc:  # 실적 일정은 보조 정보이므로 전체 실행을 멈추지 않고 경고로 남긴다
            logger.warning("[%s] 실적 발표일 조회 실패: %r", ticker, exc)
    return result


def business_days_until(data_date: pd.Timestamp, target: date | None) -> int | None:
    """기준일 다음 날부터 target까지의 영업일 수(주말만 제외, 공휴일은 고려하지 않음).

    target이 기준일과 같으면 0, 과거이거나 없으면 None.
    """
    if target is None:
        return None
    start = data_date.date()
    if target < start:
        return None
    return int(np.busday_count(start, target))


def load_events(config: dict[str, Any]) -> dict[str, list[date]]:
    """config/events.yaml에서 FOMC·CPI 발표일을 읽는다(파일이 없으면 빈 목록)."""
    path = resolve_path(config["paths"]["events"])
    if not path.exists():
        return {"fomc": [], "cpi": []}
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    events: dict[str, list[date]] = {}
    for key in ("fomc", "cpi"):
        events[key] = sorted(pd.Timestamp(d).date() for d in (raw.get(key) or []))
    return events


# --------------------------------------------------------------------------- 예측 기록


def read_predictions(config: dict[str, Any]) -> pd.DataFrame:
    """data/predictions.csv를 읽는다(없으면 빈 표)."""
    path = resolve_path(config["paths"]["predictions"])
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


def upsert_predictions(existing: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
    """(date, ticker)가 같은 행은 새 행으로 바꾸고, 없는 행은 추가한다."""
    if existing.empty:
        merged = new_rows.copy()
    else:
        keys = set(zip(new_rows["date"], new_rows["ticker"]))
        keep = [key not in keys for key in zip(existing["date"], existing["ticker"])]
        merged = pd.concat([existing[keep], new_rows], ignore_index=True)
    return merged.sort_values(["date", "ticker"]).reset_index(drop=True)


# --------------------------------------------------------------------------- 실행


def _float(value: Any) -> float | None:
    """JSON에 넣을 수 있도록 NaN을 None으로 바꾼다."""
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) else value


def run_daily(
    config: dict[str, Any],
    skip_fetch: bool = False,
    skip_site: bool = False,
    skip_notify: bool = False,
    earnings_provider: EarningsProvider | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """일일 실행 전체를 수행하고, 웹 페이지가 읽는 최신 상태(latest.json의 내용)를 반환한다."""
    now = now or datetime.now(ZoneInfo("UTC"))
    tickers: list[str] = list(config["tickers"])
    horizons: list[int] = [int(h) for h in config["horizons"]]
    primary = int(config["primary_horizon"])
    mode: str = config["signal"]["mode"]
    alerts: list[dict[str, str]] = []

    # 1. 데이터 갱신
    if not skip_fetch:
        fetch_all(config, now)

    # 2. 변수 계산
    features = build_features(config)

    # 3. 저장된 모델 불러오기
    model_dir = latest_model_dir(config)
    bundles, metadata = load_models(model_dir)
    model_version = model_dir.name
    if metadata["features"] != feature_columns(features):
        raise RuntimeError("모델이 학습한 변수 목록과 현재 변수 목록이 다릅니다. 다시 학습하세요.")
    if metadata["config"]["signal"]["mode"] != mode:
        logger.warning("모델 학습 때의 신호 방식(%s)과 현재 설정(%s)이 다릅니다.",
                       metadata["config"]["signal"]["mode"], mode)

    # 4. 확률과 분위수 예측(순위 계산을 위해 최근 구간 전체를 예측)
    history_days = int(config["daily"]["history_days"])
    recent = predict_recent(features, bundles, config, int(config["signal"]["rank_window"]) + history_days)
    data_date: pd.Timestamp = recent["date"].max()
    today = recent[recent["date"] == data_date].set_index("ticker")
    missing = [t for t in tickers if t not in today.index]
    if missing:
        raise RuntimeError(f"기준일 {data_date.date()}의 예측을 만들 수 없는 종목: {missing}")
    reasons = explain_latest(features, bundles, config, data_date)
    logger.info("기준일 %s, 모델 %s", data_date.date(), model_version)

    # 5. 신호 계산에 필요한 입력(σ, 시장 국면, 실적 일정)
    prices = {t: load_raw(config, t) for t in tickers}
    prices = {t: p[p.index <= data_date] for t, p in prices.items()}
    spy_prices = load_raw(config, config["benchmark"])
    spy_prices = spy_prices[spy_prices.index <= data_date]
    sma_window = int(config["features"]["market"]["spy_sma_window"])
    spy_sma = spy_prices["close"].rolling(sma_window).mean()
    regime_ok = bool(regime_ok_series(spy_prices["close"], sma_window).iloc[-1])

    provider = earnings_provider or fetch_earnings_dates
    earnings = provider(tickers)
    failed = [t for t in tickers if t not in earnings]
    if failed:
        alerts.append({"type": "earnings", "level": "warning",
                       "message": f"실적 발표일을 조회하지 못했습니다: {', '.join(failed)} (실적 필터 미적용)"})
    block_days = int(config["filters"]["earnings_block_days"])

    rows: list[dict[str, Any]] = []
    for ticker in tickers:
        p = today.loc[ticker]
        sigma = float(compute_sigma(prices[ticker]["close"], config["label"]["vol_window"]).iloc[-1])
        earnings_date = earnings.get(ticker)
        days_to_earnings = business_days_until(data_date, earnings_date)
        blocked = days_to_earnings is not None and days_to_earnings <= block_days
        score = float(p["rank"]) if mode == "rank" else float(p[f"p_{primary}"])
        row: dict[str, Any] = {
            "date": data_date,
            "ticker": ticker,
            "model_version": model_version,
            "signal_mode": mode,
            "close": float(prices[ticker]["close"].iloc[-1]),
            "score": score,
            "rank": float(p["rank"]),
            "sigma": sigma,
            "regime_ok": regime_ok,
            "earnings_blocked": blocked,
            "earnings_date": earnings_date.isoformat() if earnings_date else None,
            "buy_signal": is_buy_signal(score, regime_ok, blocked, config),
        }
        for h in horizons:
            row[f"p_{h}"] = float(p[f"p_{h}"])
            row[f"p_raw_{h}"] = float(p[f"p_raw_{h}"])
            for q in config["model"]["quantiles"]:
                col = f"{quantile_column(float(q))}_{h}"
                row[col] = float(p[col])
        rows.append(row)
        if blocked:
            alerts.append({"type": "earnings", "level": "info",
                           "message": f"{ticker}: 실적 발표({earnings_date})까지 {days_to_earnings}거래일 — 신규 매수 보류"})
    new_rows = pd.DataFrame(rows)

    # 6. 예측 기록에 넣고(같은 날짜·종목은 덮어씀) 가상 매매를 재생
    predictions = upsert_predictions(read_predictions(config), new_rows)
    results, ledger, equity = update_paper_trading(predictions, prices, spy_prices, config)

    # 7. 오늘의 판단
    summaries: dict[str, dict[str, Any]] = {}
    for ticker in tickers:
        result = results[ticker]
        row = new_rows[new_rows["ticker"] == ticker].iloc[0]
        position = result.open_position
        probs = {h: float(row[f"p_{h}"]) for h in horizons}
        medians = {h: float(row[f"q50_{h}"]) for h in horizons}
        closed_today = [t for t in result.trades if t["exit_date"] == data_date and t["exit_reason"] in (EXIT_TP, EXIT_SL)]
        trailing = None
        if result.pending_buy_horizon is not None:
            decision, note, horizon = DECISION_BUY, "다음 거래일 시가에 매수", result.pending_buy_horizon
        elif position is not None and position.pending_exit is not None:
            decision = DECISION_SELL
            note = f"{EXIT_REASON_LABELS[position.pending_exit]} — 다음 거래일 시가에 매도"
            horizon = position.horizon
        elif position is None and closed_today:
            decision = DECISION_SELL
            note = f"오늘 장중 {EXIT_REASON_LABELS[closed_today[-1]['exit_reason']]} 도달로 청산됨"
            horizon = recommended_horizon(probs, medians)
        else:
            decision = DECISION_HOLD
            note = f"보유 중({position.days_held}일째)" if position is not None else "미보유"
            horizon = position.horizon if position is not None else recommended_horizon(probs, medians)

        if position is not None:
            target, stop, stop_width = position.target_price, position.stop_price, position.stop_width
            trailing = position.trailing_stop_price
            basis = "보유 포지션 기준"
        else:
            tp_width, stop_width = barrier_widths(float(row["sigma"]), int(horizon), config)
            target = float(row["close"]) * (1.0 + tp_width)
            stop = float(row["close"]) * (1.0 - stop_width)
            basis = "기준 종가에 진입한다고 가정"
        summaries[ticker] = {
            "decision": decision,
            "decision_note": note,
            "holding": position is not None,
            "rec_horizon": int(horizon),
            "target_price": float(target),
            "stop_price": float(stop),
            "trailing_stop_price": _float(trailing),
            "price_basis": basis,
            "stop_width": float(stop_width),
            "amount_krw": position_size_krw(float(stop_width), config),
            "reasons": reasons[ticker],
        }

    decision_cols = pd.DataFrame(
        [
            {
                "date": data_date,
                "ticker": t,
                "decision": s["decision"],
                "decision_note": s["decision_note"],
                "rec_horizon": s["rec_horizon"],
                "target_price": s["target_price"],
                "stop_price": s["stop_price"],
                "trailing_stop_price": s["trailing_stop_price"],
                "amount_krw": s["amount_krw"],
                "reasons": " / ".join(r["text"] for r in s["reasons"]),
            }
            for t, s in summaries.items()
        ]
    )
    new_rows = new_rows.merge(decision_cols, on=["date", "ticker"], validate="one_to_one")
    predictions = upsert_predictions(read_predictions(config), new_rows)

    # 8. 실제 결과 채우기와 성능 모니터링
    predictions = fill_outcomes(predictions, prices, config)
    predictions_path = resolve_path(config["paths"]["predictions"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False, encoding="utf-8")
    reference = (metadata.get("reference") or {}).get("precision")
    monitoring = performance_check(predictions, reference, config)
    if monitoring["warning"]:
        alerts.append({"type": "performance", "level": "warning", "message": monitoring["message"]})

    # 9. 그 밖의 알림: 주요 일정, 상관관계
    events = load_events(config)
    window_days = int(config["daily"]["event_window_days"])
    if not events["fomc"] and not events["cpi"]:
        alerts.append({"type": "event", "level": "info",
                       "message": "FOMC·CPI 일정이 config/events.yaml에 입력되지 않았습니다."})
    for key, label in (("fomc", "FOMC"), ("cpi", "CPI 발표")):
        for event_date in events[key]:
            days = (event_date - data_date.date()).days
            if 0 <= days <= window_days:
                alerts.append({"type": "event", "level": "info",
                               "message": f"{label} 일정: {event_date} ({days}일 뒤)" if days else f"{label} 일정: 오늘({event_date})"})
    buy_tickers = [t for t in tickers if bool(new_rows.loc[new_rows["ticker"] == t, "buy_signal"].iloc[0])]
    if len(buy_tickers) >= 2:
        returns = pd.DataFrame({t: prices[t]["close"].pct_change() for t in buy_tickers}).dropna()
        for a, b, value in correlation_warnings(returns, buy_tickers, config):
            alerts.append({"type": "correlation", "level": "warning",
                           "message": f"{a}와 {b}에 동시에 매수 신호 — 최근 {config['correlation']['window']}일 "
                                      f"수익률 상관계수 {value:.2f}"})

    # 10. 웹 페이지가 읽을 최신 상태
    history_dates = sorted(recent["date"].unique())[-history_days:]
    history = recent[recent["date"].isin(history_dates)]
    spy_feature = features[features["date"] == data_date].iloc[0]
    latest: dict[str, Any] = {
        "generated_at_kst": now.astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M"),
        "data_date": data_date.date().isoformat(),
        "model_version": model_version,
        "signal_mode": mode,
        "market": {
            "spy_close": float(spy_prices["close"].iloc[-1]),
            "spy_sma": _float(spy_sma.iloc[-1]),
            "spy_sma_window": sma_window,
            "spy_above_sma": regime_ok,
            "regime_filter": bool(config["filters"]["regime_filter"]),
            "vix": _float(spy_feature["vix"]),
            "vix_change": _float(spy_feature[f"vix_chg_{config['features']['market']['vix_change_window']}"]),
            "vix_change_window": int(config["features"]["market"]["vix_change_window"]),
        },
        "alerts": alerts,
        "monitoring": monitoring,
        "tickers": {},
    }
    for ticker in tickers:
        row = new_rows[new_rows["ticker"] == ticker].iloc[0]
        ticker_history = history[history["ticker"] == ticker]
        latest["tickers"][ticker] = {
            **summaries[ticker],
            "close": float(row["close"]),
            "rank": float(row["rank"]),
            "score": float(row["score"]),
            "buy_signal": bool(row["buy_signal"]),
            "sigma": float(row["sigma"]),
            "earnings_date": row["earnings_date"],
            "earnings_blocked": bool(row["earnings_blocked"]),
            "probs": {str(h): float(row[f"p_{h}"]) for h in horizons},
            "quantiles": {
                str(h): {quantile_column(float(q)): float(row[f"{quantile_column(float(q))}_{h}"])
                         for q in config["model"]["quantiles"]}
                for h in horizons
            },
            "history": {
                "date": [d.date().isoformat() for d in ticker_history["date"]],
                "prob": [float(v) for v in ticker_history[f"p_{primary}"]],
                "rank": [_float(v) for v in ticker_history["rank"]],
            },
        }
    latest_path = resolve_path(config["paths"]["latest"])
    previous: dict[str, Any] | None = None
    if latest_path.exists():
        with open(latest_path, encoding="utf-8") as f:
            previous = json.load(f)
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(latest, f, ensure_ascii=False, indent=2)
    for ticker in tickers:
        s = summaries[ticker]
        logger.info("[%s] %s (%s) 확률 %.1f%% 순위 %.2f", ticker, s["decision"], s["decision_note"],
                    latest["tickers"][ticker]["probs"][str(primary)] * 100, latest["tickers"][ticker]["rank"])

    # 11. 웹 페이지 생성
    if not skip_site:
        from src.build_site import build_site  # 웹 페이지 모듈은 실행할 때만 불러온다

        build_site(config)

    # 12. 알림: 직전 실행과 비교해 판단이 바뀌었거나 새 경고가 있을 때만 보낸다
    if not skip_notify:
        notify(previous, latest, config)
    return latest


def main() -> None:
    """명령행 진입점: python -m src.run_daily [--skip-fetch] [--skip-site]"""
    parser = argparse.ArgumentParser(description="일일 실행")
    parser.add_argument("--skip-fetch", action="store_true", help="데이터를 새로 받지 않고 저장된 CSV를 사용합니다.")
    parser.add_argument("--skip-site", action="store_true", help="웹 페이지를 만들지 않습니다.")
    parser.add_argument("--skip-notify", action="store_true", help="텔레그램 알림을 보내지 않습니다.")
    args = parser.parse_args()
    setup_logging()
    run_daily(load_config(), skip_fetch=args.skip_fetch, skip_site=args.skip_site, skip_notify=args.skip_notify)


if __name__ == "__main__":
    main()
