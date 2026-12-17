"""워크 포워드 분할 모듈.

분할은 종목이 아니라 날짜(거래일 달력)를 기준으로 한다.
- 최종 확인 구간(holdout): 가장 최근 holdout_days 거래일. use_holdout=True를 명시하지
  않으면 어떤 분할에도 들어가지 않는다.
- 라벨은 최대 purge_days 거래일 뒤의 가격까지 사용하므로, 최종 확인 구간 바로 앞의
  purge_days 거래일도 분할에서 뺀다(그 날짜들의 라벨이 최종 확인 구간의 가격을 보기 때문).
- 워크 포워드: 학습 구간이 점점 늘어나고, first_test_year부터 1년 단위로 테스트한다.
  학습 구간의 끝과 테스트 구간의 시작 사이에 purge_days 거래일을 비운다.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

HOLDOUT_FOLD_NAME = "holdout"


@dataclass(frozen=True)
class Fold:
    """워크 포워드의 한 단계(학습 날짜와 테스트 날짜)."""

    name: str
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def _unique_sorted(dates: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.DatetimeIndex(dates).unique()).sort_values()


def split_holdout(
    dates: pd.DatetimeIndex | pd.Series, holdout_days: int, purge_days: int
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """전체 거래일을 (개발 구간, 최종 확인 구간)으로 나눈다.

    개발 구간은 최종 확인 구간과 그 앞의 purge 간격을 모두 뺀 날짜다.
    """
    all_dates = _unique_sorted(dates)
    if len(all_dates) <= holdout_days + purge_days:
        raise ValueError("거래일 수가 최종 확인 구간과 purge 간격보다 많아야 합니다.")
    holdout = all_dates[-holdout_days:]
    development = all_dates[: -(holdout_days + purge_days)]
    return development, holdout


def walk_forward_folds(
    dates: pd.DatetimeIndex | pd.Series,
    first_test_year: int,
    purge_days: int,
    holdout_days: int,
    use_holdout: bool = False,
) -> list[Fold]:
    """워크 포워드 분할 목록을 만든다.

    use_holdout=True이면 연도별 분할은 그대로 두고, 최종 확인 구간을 테스트로 하는
    분할 하나("holdout")를 마지막에 추가한다.
    """
    development, holdout = split_holdout(dates, holdout_days, purge_days)
    folds: list[Fold] = []
    for year in range(first_test_year, int(development[-1].year) + 1):
        test_dates = development[development.year == year]
        if len(test_dates) == 0:
            continue
        n_before = int((development < test_dates[0]).sum())
        train_dates = development[: max(n_before - purge_days, 0)]
        if len(train_dates) == 0:
            continue
        folds.append(Fold(str(year), train_dates, test_dates))
    if use_holdout:
        # development는 이미 최종 확인 구간 앞의 purge 간격을 뺀 날짜다.
        folds.append(Fold(HOLDOUT_FOLD_NAME, development, holdout))
    return folds


def early_stopping_split(
    train_dates: pd.DatetimeIndex, valid_fraction: float, purge_days: int
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """학습 구간을 (적합 구간, 조기 종료용 검증 구간)으로 나눈다.

    검증 구간은 학습 구간의 마지막 valid_fraction이고, 그 앞에 purge 간격을 둔다.
    """
    train_dates = _unique_sorted(train_dates)
    n_valid = int(round(len(train_dates) * valid_fraction))
    n_fit = len(train_dates) - n_valid - purge_days
    if n_valid <= 0 or n_fit <= 0:
        raise ValueError("학습 구간이 너무 짧아서 조기 종료용 검증 구간을 만들 수 없습니다.")
    return train_dates[:n_fit], train_dates[-n_valid:]
