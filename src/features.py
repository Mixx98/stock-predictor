"""입력 변수 계산 모듈.

모든 변수는 t일 종가까지의 데이터만으로 계산한다(미래 정보 누수 금지).
이동 창(rolling)과 지수 이동(ewm)은 과거 방향으로만 보며, shift는 양수만 사용한다.
가격 수준 자체(종가, 이동평균 값)와 종목 식별자는 변수로 내보내지 않는다.
"""
from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    add_experiment_argument,
    load_config,
    model_tickers,
    raw_csv_path,
    resolve_path,
    setup_logging,
)

logger = logging.getLogger(__name__)

PRICE_COLUMNS: list[str] = ["open", "high", "low", "close", "volume"]


def load_raw(config: dict[str, Any], ticker: str) -> pd.DataFrame:
    """data/raw/{ticker}.csv를 읽어서 날짜 인덱스의 일봉 데이터프레임으로 반환한다."""
    path = raw_csv_path(config, ticker)
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return df[PRICE_COLUMNS]


def log_return(close: pd.Series, window: int) -> pd.Series:
    """window일 로그 수익률: ln(종가_t ÷ 종가_{t-window})."""
    return np.log(close / close.shift(window))


def rsi(close: pd.Series, window: int) -> pd.Series:
    """Wilder 방식의 RSI(0~100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    # 평균 손실이 0이면 RSI는 100으로 수렴한다(0으로 나누기를 피하려고 직접 계산).
    total = avg_gain + avg_loss
    return (100.0 * avg_gain / total).where(total > 0)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    """Wilder 방식의 ATR(평균 실제 범위)."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1, skipna=False)
    return true_range.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def compute_ticker_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """한 종목의 일봉으로 종목 자체 변수를 계산한다. 입력과 같은 날짜 인덱스를 가진다."""
    fc = config["features"]
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)

    # 수익률
    for w in fc["return_windows"]:
        out[f"ret_{w}"] = log_return(close, w)

    # 추세: 종가 ÷ 단순이동평균 − 1
    for w in fc["sma_windows"]:
        out[f"sma_ratio_{w}"] = close / close.rolling(w).mean() - 1.0

    # MACD 히스토그램 ÷ 종가
    m = fc["macd"]
    ema_fast = close.ewm(span=m["fast"], adjust=False, min_periods=m["fast"]).mean()
    ema_slow = close.ewm(span=m["slow"], adjust=False, min_periods=m["slow"]).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=m["signal"], adjust=False, min_periods=m["signal"]).mean()
    out["macd_hist_pct"] = (macd_line - signal_line) / close

    # 과열·침체
    out[f"rsi_{fc['rsi_window']}"] = rsi(close, fc["rsi_window"])
    b = fc["bollinger"]
    mid = close.rolling(b["window"]).mean()
    std = close.rolling(b["window"]).std(ddof=0)
    lower = mid - b["num_std"] * std
    upper = mid + b["num_std"] * std
    # 밴드 안에서의 위치: 하단 0, 상단 1 (밴드를 벗어나면 0 미만 또는 1 초과)
    out["bb_pos"] = (close - lower) / (upper - lower)

    # 변동성
    daily_ret = log_return(close, 1)
    vol_short, vol_long = fc["vol_windows"]
    out[f"vol_{vol_short}"] = daily_ret.rolling(vol_short).std()
    out[f"vol_{vol_long}"] = daily_ret.rolling(vol_long).std()
    out["atr_pct"] = atr(high, low, close, fc["atr_window"]) / close
    out["vol_ratio"] = out[f"vol_{vol_short}"] / out[f"vol_{vol_long}"]

    # 거래량
    out["volume_ratio"] = volume / volume.rolling(fc["volume_window"]).mean()

    # 고점·저점 거리
    rw = fc["range_window"]
    out[f"dist_high_{rw}"] = close / high.rolling(rw).max() - 1.0
    out[f"dist_low_{rw}"] = close / low.rolling(rw).min() - 1.0

    return out.replace([np.inf, -np.inf], np.nan)


def compute_market_features(
    spy: pd.DataFrame,
    vix: pd.DataFrame,
    tnx: pd.DataFrame,
    dxy: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """시장 변수를 SPY의 거래일 달력 위에서 계산한다.

    VIX·금리·달러 인덱스는 거래일이 SPY와 조금 다르므로, SPY 달력에 맞춰
    "그 날짜까지의 가장 최근 값"으로 채운다(앞 방향 채움이므로 미래 값은 쓰지 않는다).
    """
    mc = config["features"]["market"]
    spy_close = spy["close"]
    out = pd.DataFrame(index=spy.index)

    for w in mc["spy_return_windows"]:
        out[f"spy_ret_{w}"] = log_return(spy_close, w)
    sw = mc["spy_sma_window"]
    out[f"spy_sma_ratio_{sw}"] = spy_close / spy_close.rolling(sw).mean() - 1.0

    vix_close = vix["close"].reindex(spy.index, method="ffill")
    tnx_close = tnx["close"].reindex(spy.index, method="ffill")
    dxy_close = dxy["close"].reindex(spy.index, method="ffill")

    out["vix"] = vix_close
    out[f"vix_chg_{mc['vix_change_window']}"] = vix_close.diff(mc["vix_change_window"])
    out[f"tnx_chg_{mc['tnx_change_window']}"] = tnx_close.diff(mc["tnx_change_window"])
    out[f"dxy_ret_{mc['dxy_return_window']}"] = log_return(dxy_close, mc["dxy_return_window"])

    return out.replace([np.inf, -np.inf], np.nan)


def build_feature_table(
    stock_frames: dict[str, pd.DataFrame],
    spy: pd.DataFrame,
    vix: pd.DataFrame,
    tnx: pd.DataFrame,
    dxy: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """모든 종목의 변수를 (date, ticker) 긴 형식의 표로 만든다.

    ticker 열은 행을 구분하는 키일 뿐이며 학습 변수가 아니다.
    학습에 쓸 열 목록은 feature_columns()로 얻는다.
    """
    mc = config["features"]["market"]
    market = compute_market_features(spy, vix, tnx, dxy, config)
    rel_w = mc["relative_return_window"]
    spy_rel_ret = log_return(spy["close"], rel_w)

    parts: list[pd.DataFrame] = []
    for ticker, df in stock_frames.items():
        feats = compute_ticker_features(df, config)
        feats = feats.join(market, how="left")
        # 종목 수익률 − SPY 수익률(같은 기간)
        feats[f"rel_ret_{rel_w}"] = log_return(df["close"], rel_w) - spy_rel_ret.reindex(df.index)
        feats.insert(0, "ticker", ticker)
        feats.index.name = "date"
        parts.append(feats.reset_index())

    table = pd.concat(parts, ignore_index=True)
    return table.sort_values(["date", "ticker"]).reset_index(drop=True)


def feature_columns(table: pd.DataFrame) -> list[str]:
    """변수 표에서 학습 변수 열 이름만 골라 반환한다(키 열 제외)."""
    return [c for c in table.columns if c not in ("date", "ticker")]


def build_features(config: dict[str, Any]) -> pd.DataFrame:
    """원본 CSV를 읽어서 변수 표를 만들고 parquet으로 저장한다."""
    stock_frames = {t: load_raw(config, t) for t in model_tickers(config)}
    mt = config["market_tickers"]
    table = build_feature_table(
        stock_frames,
        spy=load_raw(config, config["benchmark"]),
        vix=load_raw(config, mt["vix"]),
        tnx=load_raw(config, mt["tnx"]),
        dxy=load_raw(config, mt["dxy"]),
        config=config,
    )
    out_dir = resolve_path(config["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "features.parquet"
    table.to_parquet(out_path, index=False)
    logger.info(
        "변수 저장: %s (행 %d개, 변수 %d개)", out_path, len(table), len(feature_columns(table))
    )
    return table


def main() -> None:
    """명령행 진입점: python -m src.features"""
    parser = argparse.ArgumentParser(description="입력 변수 계산")
    add_experiment_argument(parser)
    args = parser.parse_args()
    setup_logging()
    build_features(load_config(experiment=args.experiment))


if __name__ == "__main__":
    main()
