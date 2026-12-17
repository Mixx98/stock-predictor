"""fetch_data의 순수 함수 테스트(네트워크를 사용하지 않는다)."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.fetch_data import drop_unfinished_rows, normalize_columns, validate

NY = "America/New_York"


def make_frame(dates: list[str]) -> pd.DataFrame:
    index = pd.DatetimeIndex(dates, name="date")
    return pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 100.0}, index=index
    )


def test_normalize_multiindex_columns() -> None:
    # yfinance 1.8.0의 yf.download()가 반환하는 (Price, Ticker) 구조를 흉내 낸다.
    columns = pd.MultiIndex.from_tuples(
        [("Close", "AAPL"), ("High", "AAPL"), ("Low", "AAPL"), ("Open", "AAPL"), ("Volume", "AAPL")],
        names=["Price", "Ticker"],
    )
    raw = pd.DataFrame(
        [[1.5, 2.0, 0.5, 1.0, 100]], columns=columns, index=pd.DatetimeIndex(["2024-01-02"], name="Date")
    )
    out = normalize_columns(raw)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.name == "date"
    assert out.iloc[0].tolist() == [1.0, 2.0, 0.5, 1.5, 100.0]


def test_drop_today_before_close() -> None:
    df = make_frame(["2024-01-02", "2024-01-03"])
    now = datetime(2024, 1, 3, 15, 59, tzinfo=ZoneInfo(NY))
    out = drop_unfinished_rows(df, now, NY, "16:00")
    assert out.index.max() == pd.Timestamp("2024-01-02")


def test_keep_today_after_close() -> None:
    df = make_frame(["2024-01-02", "2024-01-03"])
    now = datetime(2024, 1, 3, 16, 0, tzinfo=ZoneInfo(NY))
    out = drop_unfinished_rows(df, now, NY, "16:00")
    assert out.index.max() == pd.Timestamp("2024-01-03")


def test_drop_uses_market_timezone() -> None:
    # 한국 시간 1월 4일 오전 5시는 뉴욕 1월 3일 오후 3시 → 1월 3일 행은 아직 미완성
    df = make_frame(["2024-01-02", "2024-01-03", "2024-01-04"])
    now = datetime(2024, 1, 4, 5, 0, tzinfo=ZoneInfo("Asia/Seoul"))
    out = drop_unfinished_rows(df, now, NY, "16:00")
    assert out.index.max() == pd.Timestamp("2024-01-02")


def test_validate_counts_issues() -> None:
    df = make_frame(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"])
    df.iloc[2, df.columns.get_loc("close")] = np.nan
    df.iloc[3, df.columns.get_loc("low")] = 0.0
    df.iloc[3, df.columns.get_loc("volume")] = 0.0
    issues = validate(df, "TEST", check_volume=True)
    assert issues == {
        "missing_rows": 1,
        "duplicate_dates": 1,
        "nonpositive_price_rows": 1,
        "zero_volume_rows": 1,
    }
    assert validate(df, "TEST", check_volume=False)["zero_volume_rows"] == 0
