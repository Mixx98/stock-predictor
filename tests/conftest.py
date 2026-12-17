"""테스트 공용 도구. 합성 데이터는 tests/ 안에서만 만든다."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture(autouse=True)
def no_telegram_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """테스트가 실제 텔레그램 메시지를 보내지 않도록 알림 환경 변수를 지운다."""
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)


@pytest.fixture()
def config() -> dict[str, Any]:
    """실제 설정 파일의 복사본(테스트에서 자유롭게 수정 가능)."""
    return copy.deepcopy(load_config())


def make_ohlcv(rows: list[tuple[float, float, float, float]], start: str = "2024-01-01") -> pd.DataFrame:
    """(시가, 고가, 저가, 종가) 목록으로 영업일 인덱스의 일봉을 만든다."""
    index = pd.bdate_range(start=start, periods=len(rows), name="date")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index, dtype=float)
    df["volume"] = 1000.0
    return df


def make_random_ohlcv(n: int, seed: int, start_price: float = 100.0) -> pd.DataFrame:
    """난수 걸음으로 만든 합성 일봉(시드 고정)."""
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0.0, 0.005, n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.01, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.01, n))
    index = pd.bdate_range(start="2020-01-01", periods=n, name="date")
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(1_000, 10_000, n).astype(float),
        },
        index=index,
    )
