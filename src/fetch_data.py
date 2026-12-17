"""yfinance에서 일봉 데이터를 받아 data/raw/{ticker}.csv로 저장하는 모듈.

- 분할·배당이 반영된 수정 가격(auto_adjust=True)을 사용한다.
- 수정 가격은 배당이 발생할 때마다 과거 값이 바뀌므로, 매번 전체 기간을 다시 받아 덮어쓴다.
- 실행 시점에 미국 정규장이 끝나지 않은 날짜의 행은 제외한다.
- 다운로드가 실패하면 가짜 데이터로 대체하지 않고 오류로 끝낸다.

yfinance 1.8.0에서 확인한 사실: yf.download()는 티커가 하나여도 열이
(Price, Ticker) 2단계 다중 인덱스이고, 날짜 인덱스는 시간대 정보가 없다.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from src.config import (
    add_experiment_argument,
    all_download_tickers,
    load_config,
    raw_csv_path,
    setup_logging,
)

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS: list[str] = ["open", "high", "low", "close", "volume"]
PRICE_ONLY_COLUMNS: list[str] = ["open", "high", "low", "close"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance 반환값의 열을 소문자 단일 인덱스(open/high/low/close/volume)로 맞춘다."""
    if isinstance(df.columns, pd.MultiIndex):
        # (Price, Ticker) 구조에서 Price 단계만 남긴다.
        level = "Price" if "Price" in df.columns.names else 0
        df = df.copy()
        df.columns = df.columns.get_level_values(level)
    df = df.rename(columns={c: str(c).lower() for c in df.columns})
    missing = [c for c in OUTPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"필요한 열이 없습니다: {missing} (받은 열: {list(df.columns)})")
    out = df[OUTPUT_COLUMNS].copy()
    index = pd.DatetimeIndex(out.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    out.index = index.normalize()
    out.index.name = "date"
    return out


def drop_unfinished_rows(
    df: pd.DataFrame, now: datetime, market_timezone: str, market_close_time: str
) -> pd.DataFrame:
    """미국 정규장이 아직 끝나지 않은 날짜의 행을 제외한다.

    now를 시장 시간대로 바꿔서, 장 종료 시각 이전이면 오늘 날짜의 행부터,
    이후이면 내일 날짜의 행부터 제외한다.
    """
    local_now = now.astimezone(ZoneInfo(market_timezone))
    close_hour, close_minute = (int(x) for x in market_close_time.split(":"))
    today = pd.Timestamp(local_now.date())
    if local_now.time() >= time(close_hour, close_minute):
        last_complete = today
    else:
        last_complete = today - pd.Timedelta(days=1)
    return df[df.index <= last_complete]


def validate(df: pd.DataFrame, ticker: str, check_volume: bool) -> dict[str, int]:
    """결측, 중복 날짜, 0 이하의 가격, 거래량 0인 행을 검사하고 문제가 있으면 경고를 남긴다."""
    issues: dict[str, int] = {
        "missing_rows": int(df[PRICE_ONLY_COLUMNS].isna().any(axis=1).sum()),
        "duplicate_dates": int(df.index.duplicated().sum()),
        "nonpositive_price_rows": int((df[PRICE_ONLY_COLUMNS] <= 0).any(axis=1).sum()),
        "zero_volume_rows": int((df["volume"] == 0).sum()) if check_volume else 0,
    }
    messages = {
        "missing_rows": "가격이 결측인 행",
        "duplicate_dates": "중복 날짜",
        "nonpositive_price_rows": "0 이하의 가격이 있는 행",
        "zero_volume_rows": "거래량이 0인 행",
    }
    for key, count in issues.items():
        if count > 0:
            logger.warning("[%s] %s: %d개", ticker, messages[key], count)
    return issues


def download_ticker(ticker: str, start_date: str) -> pd.DataFrame:
    """한 티커의 전체 기간 일봉(수정 가격)을 받는다. 빈 결과는 오류로 처리한다."""
    raw = yf.download(
        ticker,
        start=start_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"{ticker}: yfinance가 빈 데이터를 반환했습니다.")
    return normalize_columns(raw)


def fetch_all(config: dict[str, Any], now: datetime | None = None) -> dict[str, dict[str, Any]]:
    """모든 티커를 받아서 CSV로 저장한다. 하나라도 실패하면 마지막에 예외를 던진다."""
    now = now or datetime.now(ZoneInfo("UTC"))
    data_cfg = config["data"]
    skip_volume = set(data_cfg["skip_volume_check"])
    summary: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}

    for ticker in all_download_tickers(config):
        try:
            df = download_ticker(ticker, config["start_date"])
            before = len(df)
            df = drop_unfinished_rows(
                df, now, data_cfg["market_timezone"], data_cfg["market_close_time"]
            )
            dropped = before - len(df)
            if df.empty:
                raise RuntimeError(f"{ticker}: 장 마감 전 행을 제외하니 데이터가 없습니다.")
            issues = validate(df, ticker, check_volume=ticker not in skip_volume)
            path = raw_csv_path(config, ticker)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path)
            summary[ticker] = {
                "rows": len(df),
                "first": df.index[0].date().isoformat(),
                "last": df.index[-1].date().isoformat(),
                "dropped_unfinished": dropped,
                **issues,
            }
            logger.info(
                "[%s] 저장 완료: %d행 (%s ~ %s), 장 마감 전 제외 %d행",
                ticker, len(df), summary[ticker]["first"], summary[ticker]["last"], dropped,
            )
        except Exception as exc:  # 실패한 티커를 모두 모아서 보고하기 위해 계속 진행한다
            logger.error("[%s] 다운로드 실패: %r", ticker, exc)
            failures[ticker] = repr(exc)

    if failures:
        raise RuntimeError(f"다운로드에 실패한 티커가 있습니다: {failures}")
    return summary


def main() -> None:
    """명령행 진입점: python -m src.fetch_data"""
    parser = argparse.ArgumentParser(description="일봉 데이터 다운로드")
    add_experiment_argument(parser)
    args = parser.parse_args()
    setup_logging()
    config = load_config(experiment=args.experiment)
    try:
        summary = fetch_all(config)
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
