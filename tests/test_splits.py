"""분할 테스트: 날짜 겹침, purge 간격, 최종 확인 구간 제외를 확인한다."""
from __future__ import annotations

import pandas as pd
import pytest

from src.splits import HOLDOUT_FOLD_NAME, early_stopping_split, split_holdout, walk_forward_folds

PURGE = 20
HOLDOUT = 252
FIRST_YEAR = 2017


@pytest.fixture()
def dates() -> pd.DatetimeIndex:
    # 2011년부터 2026년 말까지의 영업일(합성 달력)
    return pd.bdate_range("2011-01-03", "2026-12-16")


def test_train_and_test_do_not_overlap(dates: pd.DatetimeIndex) -> None:
    folds = walk_forward_folds(dates, FIRST_YEAR, PURGE, HOLDOUT)
    assert len(folds) > 0
    for fold in folds:
        assert len(fold.train_dates.intersection(fold.test_dates)) == 0
        assert fold.train_dates.max() < fold.test_dates.min()


def test_purge_gap_is_kept(dates: pd.DatetimeIndex) -> None:
    for fold in walk_forward_folds(dates, FIRST_YEAR, PURGE, HOLDOUT):
        between = dates[(dates > fold.train_dates.max()) & (dates < fold.test_dates.min())]
        assert len(between) == PURGE


def test_holdout_is_excluded_by_default(dates: pd.DatetimeIndex) -> None:
    holdout = dates[-HOLDOUT:]
    folds = walk_forward_folds(dates, FIRST_YEAR, PURGE, HOLDOUT)
    for fold in folds:
        assert len(fold.train_dates.intersection(holdout)) == 0
        assert len(fold.test_dates.intersection(holdout)) == 0
    # 라벨이 최종 확인 구간의 가격을 보지 않도록, 그 앞의 purge 간격도 쓰지 않는다.
    last_used = max(fold.test_dates.max() for fold in folds)
    between = dates[(dates > last_used) & (dates < holdout.min())]
    assert len(between) == PURGE
    assert all(fold.name != HOLDOUT_FOLD_NAME for fold in folds)


def test_folds_are_yearly_and_expanding(dates: pd.DatetimeIndex) -> None:
    folds = walk_forward_folds(dates, FIRST_YEAR, PURGE, HOLDOUT)
    assert folds[0].name == str(FIRST_YEAR)
    for prev, cur in zip(folds, folds[1:]):
        assert int(cur.name) == int(prev.name) + 1
        assert len(cur.train_dates) > len(prev.train_dates)
        assert cur.train_dates[0] == prev.train_dates[0]
    for fold in folds:
        assert set(fold.test_dates.year) == {int(fold.name)}
    # 테스트 구간끼리는 서로 겹치지 않는다.
    all_test = folds[0].test_dates.append([f.test_dates for f in folds[1:]])
    assert all_test.is_unique


def test_use_holdout_adds_one_fold(dates: pd.DatetimeIndex) -> None:
    base = walk_forward_folds(dates, FIRST_YEAR, PURGE, HOLDOUT)
    with_holdout = walk_forward_folds(dates, FIRST_YEAR, PURGE, HOLDOUT, use_holdout=True)
    assert len(with_holdout) == len(base) + 1
    last = with_holdout[-1]
    assert last.name == HOLDOUT_FOLD_NAME
    assert last.test_dates.equals(dates[-HOLDOUT:])
    between = dates[(dates > last.train_dates.max()) & (dates < last.test_dates.min())]
    assert len(between) == PURGE
    # 연도별 분할은 옵션과 무관하게 같다.
    for a, b in zip(base, with_holdout):
        assert a.train_dates.equals(b.train_dates) and a.test_dates.equals(b.test_dates)


def test_split_holdout_sizes(dates: pd.DatetimeIndex) -> None:
    development, holdout = split_holdout(dates, HOLDOUT, PURGE)
    assert len(holdout) == HOLDOUT
    assert len(development) == len(dates) - HOLDOUT - PURGE


def test_early_stopping_split(dates: pd.DatetimeIndex) -> None:
    train_dates = dates[:1000]
    fit_dates, valid_dates = early_stopping_split(train_dates, 0.15, PURGE)
    assert len(valid_dates) == 150
    assert valid_dates[-1] == train_dates[-1]
    assert len(fit_dates) == 1000 - 150 - PURGE
    between = train_dates[(train_dates > fit_dates.max()) & (train_dates < valid_dates.min())]
    assert len(between) == PURGE
