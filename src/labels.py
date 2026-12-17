"""트리플 배리어 방식의 라벨 계산 모듈.

날짜 t의 라벨은 t+1일 시가에 진입해서 최대 h거래일(t+1 ~ t+h) 보유했을 때의 결과다.
라벨은 정의상 미래 데이터를 사용하므로 학습의 정답으로만 쓰고, 변수로는 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    add_experiment_argument,
    load_config,
    model_tickers,
    resolve_path,
    setup_logging,
)
from src.features import load_raw

logger = logging.getLogger(__name__)

EXIT_TP = "tp"
EXIT_SL = "sl"
EXIT_TIME = "time"


def compute_labels(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """한 종목의 일봉으로 모든 horizon의 라벨을 계산한다.

    반환 열(입력과 같은 날짜 인덱스):
      sigma, entry_price,
      horizon h마다: tp_price_h, sl_price_h, label_h, exit_date_h, exit_reason_h,
                     realized_return_h(비용 차감), holding_days_h, fwd_log_return_h
    미래 h일의 데이터가 없는 행은 라벨 관련 값이 모두 결측이다.
    """
    lc = config["label"]
    cost = float(config["cost_per_side"])
    round_trip_cost = 2.0 * cost
    mode: str = lc["mode"]
    if mode not in ("volatility", "fixed"):
        raise ValueError(f"알 수 없는 label.mode: {mode}")

    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    dates = df.index.to_numpy()
    n = len(df)

    # σ: t일 기준 최근 vol_window일 일간 로그 수익률의 표준편차(t일 종가까지의 정보)
    sigma_series = np.log(df["close"] / df["close"].shift(1)).rolling(lc["vol_window"]).std()
    sigma = sigma_series.to_numpy(dtype=float)

    # 진입가: t+1일 시가(마지막 행은 결측)
    entry = np.full(n, np.nan)
    entry[:-1] = open_[1:]

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["entry_price"] = entry

    for h in config["horizons"]:
        if mode == "volatility":
            width = sigma * math.sqrt(h)
            tp = entry * (1.0 + lc["tp_mult"] * width)
            sl = entry * (1.0 - lc["sl_mult"] * width)
        else:
            tp = entry * (1.0 + lc["fixed_tp"])
            sl = entry * (1.0 - lc["fixed_sl"])

        label = np.full(n, np.nan)
        realized = np.full(n, np.nan)
        holding = np.full(n, np.nan)
        exit_date = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        exit_reason: list[str | None] = [None] * n
        fwd = np.full(n, np.nan)

        for t in range(n - h):  # t+h가 데이터 안에 있어야 한다
            fwd[t] = math.log(close[t + h] / close[t])
            e, tp_t, sl_t = entry[t], tp[t], sl[t]
            if not (np.isfinite(e) and np.isfinite(tp_t) and np.isfinite(sl_t)):
                continue  # σ를 계산할 수 없는 초기 구간

            exit_price = close[t + h]
            reason = EXIT_TIME
            exit_idx = t + h
            for d in range(t + 1, t + h + 1):
                # 시가가 이미 손절가·목표가를 넘어서 시작하면 그 시가에 청산
                if open_[d] <= sl_t:
                    exit_price, reason, exit_idx = open_[d], EXIT_SL, d
                    break
                if open_[d] >= tp_t:
                    exit_price, reason, exit_idx = open_[d], EXIT_TP, d
                    break
                # 같은 날 둘 다 도달하면 손절가에 먼저 도달한 것으로 처리(손절을 먼저 검사)
                if low[d] <= sl_t:
                    exit_price, reason, exit_idx = sl_t, EXIT_SL, d
                    break
                if high[d] >= tp_t:
                    exit_price, reason, exit_idx = tp_t, EXIT_TP, d
                    break

            gross = exit_price / e - 1.0
            if reason == EXIT_TP:
                label[t] = 1.0
            elif reason == EXIT_SL:
                label[t] = 0.0
            else:
                label[t] = 1.0 if gross > round_trip_cost else 0.0
            realized[t] = gross - round_trip_cost
            holding[t] = exit_idx - t  # 진입일에 청산하면 1
            exit_date[t] = dates[exit_idx]
            exit_reason[t] = reason

        valid = ~np.isnan(label)
        out[f"tp_price_{h}"] = np.where(valid, tp, np.nan)
        out[f"sl_price_{h}"] = np.where(valid, sl, np.nan)
        out[f"label_{h}"] = label
        out[f"exit_date_{h}"] = exit_date
        out[f"exit_reason_{h}"] = pd.array(exit_reason, dtype="string")
        out[f"realized_return_{h}"] = realized
        out[f"holding_days_{h}"] = holding
        out[f"fwd_log_return_{h}"] = fwd

    return out


def build_label_table(
    stock_frames: dict[str, pd.DataFrame], config: dict[str, Any]
) -> pd.DataFrame:
    """모든 종목의 라벨을 (date, ticker) 긴 형식의 표로 만든다."""
    parts: list[pd.DataFrame] = []
    for ticker, df in stock_frames.items():
        labels = compute_labels(df, config)
        labels.insert(0, "ticker", ticker)
        labels.index.name = "date"
        parts.append(labels.reset_index())
    table = pd.concat(parts, ignore_index=True)
    return table.sort_values(["date", "ticker"]).reset_index(drop=True)


def build_labels(config: dict[str, Any]) -> pd.DataFrame:
    """원본 CSV를 읽어서 라벨 표를 만들고 parquet으로 저장한다."""
    stock_frames = {t: load_raw(config, t) for t in model_tickers(config)}
    table = build_label_table(stock_frames, config)
    out_dir = resolve_path(config["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "labels.parquet"
    table.to_parquet(out_path, index=False)
    logger.info("라벨 저장: %s (행 %d개)", out_path, len(table))
    return table


def main() -> None:
    """명령행 진입점: python -m src.labels"""
    parser = argparse.ArgumentParser(description="라벨 계산")
    add_experiment_argument(parser)
    args = parser.parse_args()
    setup_logging()
    build_labels(load_config(experiment=args.experiment))


if __name__ == "__main__":
    main()
