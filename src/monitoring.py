"""성능 모니터링 모듈.

- 예측 기록에 실제 결과(이득·손해, 실현 수익률)를 채운다. 결과는 primary_horizon의 트리플 배리어
  라벨과 같은 정의다(화면의 "이득 확률"이 예측하는 대상).
- 최근에 결과가 확정된 매수 신호의 적중률을 검증 때의 정밀도와 비교해서 경고를 만든다.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.labels import compute_labels

logger = logging.getLogger(__name__)


def fill_outcomes(
    predictions: pd.DataFrame, prices: dict[str, pd.DataFrame], config: dict[str, Any]
) -> pd.DataFrame:
    """결과가 확정된 예측 행에 실제 결과를 채운다.

    확정 = 예측일 이후 primary_horizon 거래일의 가격이 모두 있어서 라벨을 계산할 수 있는 상태.
    매번 전체 가격으로 다시 계산하므로 여러 번 실행해도 결과가 같다.
    """
    horizon = config["primary_horizon"]
    out = predictions.copy()
    out["outcome_label"] = np.nan
    out["outcome_return"] = np.nan
    out["outcome_date"] = None
    for ticker in config["tickers"]:
        labels = compute_labels(prices[ticker], config)
        mask = out["ticker"] == ticker
        dates = out.loc[mask, "date"]
        out.loc[mask, "outcome_label"] = labels[f"label_{horizon}"].reindex(dates).to_numpy()
        out.loc[mask, "outcome_return"] = labels[f"realized_return_{horizon}"].reindex(dates).to_numpy()
        exit_dates = labels[f"exit_date_{horizon}"].reindex(dates)
        out.loc[mask, "outcome_date"] = [d.date().isoformat() if pd.notna(d) else None for d in exit_dates]
    return out


def performance_check(
    predictions: pd.DataFrame, reference_precision: float | None, config: dict[str, Any]
) -> dict[str, Any]:
    """최근 window개의 종료된 매수 신호의 적중률을 기준 정밀도와 비교한다.

    적중률이 기준 정밀도보다 tolerance 이상 낮으면 warning=True.
    종료된 매수 신호가 window개에 못 미치면 판단을 보류한다.
    """
    mc = config["monitoring"]
    window, tolerance = int(mc["window"]), float(mc["tolerance"])
    closed = predictions[predictions["buy_signal"].astype(bool) & predictions["outcome_label"].notna()]
    closed = closed.sort_values(["date", "ticker"]).tail(window)
    n = len(closed)
    result: dict[str, Any] = {
        "window": window,
        "tolerance": tolerance,
        "n_closed": n,
        "hit_rate": float(closed["outcome_label"].mean()) if n > 0 else None,
        "reference_precision": reference_precision,
        "warning": False,
        "message": None,
    }
    if reference_precision is None or (isinstance(reference_precision, float) and np.isnan(reference_precision)):
        result["message"] = "기준 정밀도가 없어 성능을 비교할 수 없습니다."
        return result
    if n < window:
        result["message"] = f"종료된 매수 신호가 {n}개로, 비교에 필요한 {window}개에 아직 못 미칩니다."
        return result
    if result["hit_rate"] < reference_precision - tolerance:
        result["warning"] = True
        result["message"] = (
            f"최근 {window}개 매수 신호의 적중률이 {result['hit_rate']:.1%}로, "
            f"검증 때의 정밀도 {reference_precision:.1%}보다 {tolerance:.0%}p 이상 낮습니다."
        )
    else:
        result["message"] = (
            f"최근 {window}개 매수 신호의 적중률 {result['hit_rate']:.1%} "
            f"(검증 때의 정밀도 {reference_precision:.1%})"
        )
    return result
