"""일일 실행 테스트: 같은 날짜에 두 번 실행해도 기록이 중복되지 않는지 확인한다.

합성 데이터로 작은 프로젝트(원본 CSV → 변수·라벨 → 모델)를 임시 폴더에 만들고,
네트워크 없이(run_daily의 skip_fetch) 일일 실행을 여러 번 돌린다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src import train
from src.config import raw_csv_path
from src.features import build_features
from src.labels import build_labels
from src.monitoring import fill_outcomes, performance_check
from src.predict import feature_label, format_feature_value
from src.run_daily import business_days_until, run_daily, upsert_predictions
from tests.conftest import make_random_ohlcv

N_DAYS = 1500


def write_raw(config: dict[str, Any], frames: dict[str, pd.DataFrame], n_rows: int) -> None:
    """합성 일봉의 앞 n_rows행을 fetch_data와 같은 형식의 CSV로 저장한다."""
    for ticker, frame in frames.items():
        path = raw_csv_path(config, ticker)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.iloc[:n_rows].to_csv(path)


@pytest.fixture()
def project(config: dict[str, Any], tmp_path: Path) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """임시 폴더에 합성 프로젝트를 만들고 (설정, 전체 합성 일봉)을 반환한다."""
    config["tickers"] = ["AAA", "BBB"]
    config["train_tickers"] = []
    config["validation"].update({"first_test_year": 2023, "holdout_days": 252, "purge_days": 20})
    config["model"].update({"n_seeds": 2, "num_boost_round": 30, "early_stopping_rounds": 5})
    config["model"]["lgbm_params"]["min_data_in_leaf"] = 20
    config["daily"]["history_days"] = 60
    for key in ("raw_dir", "processed_dir", "models_dir", "reports_dir", "site_dir"):
        config["paths"][key] = str(tmp_path / key)
    for key, name in (("predictions", "predictions.csv"), ("paper_ledger", "paper_ledger.csv"),
                      ("paper_equity", "paper_equity.csv"), ("latest", "latest.json"),
                      ("events", "events.yaml")):
        config["paths"][key] = str(tmp_path / name)

    names = config["tickers"] + [config["benchmark"]] + list(config["market_tickers"].values())
    frames = {name: make_random_ohlcv(N_DAYS, seed=i) for i, name in enumerate(names)}
    write_raw(config, frames, N_DAYS - 3)  # 마지막 3일은 "아직 오지 않은 날"로 남겨 둔다
    build_features(config)
    build_labels(config)
    train.run(config, run_date="2025-01-01")
    return config, frames


def no_earnings(tickers: list[str]) -> dict[str, Any]:
    return {t: None for t in tickers}


def read_outputs(config: dict[str, Any]) -> tuple[pd.DataFrame, str, str]:
    predictions = pd.read_csv(config["paths"]["predictions"], parse_dates=["date"])
    ledger = Path(config["paths"]["paper_ledger"]).read_text(encoding="utf-8")
    equity = Path(config["paths"]["paper_equity"]).read_text(encoding="utf-8")
    return predictions, ledger, equity


def test_run_daily_twice_does_not_duplicate(project: tuple[dict[str, Any], dict[str, pd.DataFrame]]) -> None:
    config, frames = project
    latest = run_daily(config, skip_fetch=True, skip_site=True, earnings_provider=no_earnings)
    first, ledger1, equity1 = read_outputs(config)
    assert len(first) == 2  # 종목 2개 × 하루
    assert not first.duplicated(["date", "ticker"]).any()
    assert set(first["decision"]) <= {"매수", "매도", "유지"}
    assert latest["data_date"] == frames["AAA"].index[N_DAYS - 4].date().isoformat()

    # 같은 날짜에 다시 실행: 행 수와 내용이 그대로여야 한다.
    run_daily(config, skip_fetch=True, skip_site=True, earnings_provider=no_earnings)
    second, ledger2, equity2 = read_outputs(config)
    pd.testing.assert_frame_equal(first, second)
    assert ledger1 == ledger2
    assert equity1 == equity2

    # 다음 날 데이터가 들어오면 행이 추가되고, 다시 실행해도 중복되지 않는다.
    write_raw(config, frames, N_DAYS - 2)
    run_daily(config, skip_fetch=True, skip_site=True, earnings_provider=no_earnings)
    run_daily(config, skip_fetch=True, skip_site=True, earnings_provider=no_earnings)
    third, _, equity3 = read_outputs(config)
    assert len(third) == 4
    assert not third.duplicated(["date", "ticker"]).any()
    assert third["date"].nunique() == 2
    assert len(equity3.strip().splitlines()) == 1 + 2  # 머리글 + 이틀
    # 전날의 기록은 바뀌지 않는다.
    previous = third[third["date"] == first["date"].iloc[0]].reset_index(drop=True)
    cols = ["ticker", "score", "close", "decision", "buy_signal"]
    pd.testing.assert_frame_equal(previous[cols], first[cols])


def test_run_daily_explains_predictions(project: tuple[dict[str, Any], dict[str, pd.DataFrame]]) -> None:
    config, _ = project
    latest = run_daily(config, skip_fetch=True, skip_site=True, earnings_provider=no_earnings)
    for ticker in config["tickers"]:
        info = latest["tickers"][ticker]
        assert 0.0 <= info["probs"][str(config["primary_horizon"])] <= 1.0
        assert 0.0 <= info["rank"] <= 1.0
        assert len(info["reasons"]) <= 3
        for reason in info["reasons"]:
            assert reason["direction"] in ("높임", "낮춤")
            assert (reason["contribution"] > 0) == (reason["direction"] == "높임")
        # 기여도 절댓값이 큰 순서로 정렬되어 있다.
        sizes = [abs(r["contribution"]) for r in info["reasons"]]
        assert sizes == sorted(sizes, reverse=True)
        # 분위수는 오름차순이다.
        for h in config["horizons"]:
            q = list(info["quantiles"][str(h)].values())
            assert q == sorted(q)
        assert info["stop_price"] < info["close"] < info["target_price"] or info["holding"]
        assert 0 < info["amount_krw"] <= config["risk"]["capital_krw"] * config["risk"]["max_position_ratio"]


def test_earnings_block_prevents_buy(project: tuple[dict[str, Any], dict[str, pd.DataFrame]]) -> None:
    config, frames = project
    data_date = frames["AAA"].index[N_DAYS - 4]
    soon = (data_date + pd.tseries.offsets.BDay(2)).date()
    latest = run_daily(
        config, skip_fetch=True, skip_site=True,
        earnings_provider=lambda tickers: {t: soon for t in tickers},
    )
    for ticker in config["tickers"]:
        assert latest["tickers"][ticker]["earnings_blocked"]
        assert not latest["tickers"][ticker]["buy_signal"]
        assert latest["tickers"][ticker]["decision"] != "매수"
    assert any(a["type"] == "earnings" for a in latest["alerts"])


def test_upsert_predictions_replaces_same_key() -> None:
    day1, day2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    old = pd.DataFrame({"date": [day1, day1], "ticker": ["AAA", "BBB"], "score": [0.1, 0.2]})
    new = pd.DataFrame({"date": [day1, day2], "ticker": ["AAA", "AAA"], "score": [0.9, 0.5]})
    merged = upsert_predictions(old, new)
    assert len(merged) == 3
    assert merged.loc[(merged["date"] == day1) & (merged["ticker"] == "AAA"), "score"].item() == 0.9
    assert merged.loc[(merged["date"] == day1) & (merged["ticker"] == "BBB"), "score"].item() == 0.2
    assert upsert_predictions(pd.DataFrame(), new).equals(new.sort_values(["date", "ticker"]).reset_index(drop=True))


def test_business_days_until() -> None:
    friday = pd.Timestamp("2024-01-05")
    assert business_days_until(friday, friday.date()) == 0
    assert business_days_until(friday, pd.Timestamp("2024-01-08").date()) == 1  # 다음 월요일
    assert business_days_until(friday, pd.Timestamp("2024-01-10").date()) == 3
    assert business_days_until(friday, pd.Timestamp("2024-01-04").date()) is None
    assert business_days_until(friday, None) is None


def test_performance_check(config: dict[str, Any]) -> None:
    config["monitoring"].update({"window": 30, "tolerance": 0.10})
    dates = pd.bdate_range("2024-01-01", periods=40)

    def make(labels: list[float]) -> pd.DataFrame:
        return pd.DataFrame({"date": dates[: len(labels)], "ticker": "AAA", "buy_signal": True, "outcome_label": labels})

    # 종료된 신호가 30개에 못 미치면 판단 보류
    few = performance_check(make([0.0] * 10), 0.55, config)
    assert not few["warning"] and few["n_closed"] == 10
    # 최근 30개 적중률 40% < 55% − 10%p → 경고
    bad = performance_check(make([1.0] * 10 + [1.0] * 12 + [0.0] * 18), 0.55, config)
    assert bad["n_closed"] == 30 and bad["hit_rate"] == pytest.approx(0.4) and bad["warning"]
    # 적중률 50% ≥ 45% → 경고 없음
    ok = performance_check(make([1.0] * 15 + [0.0] * 15), 0.55, config)
    assert ok["hit_rate"] == pytest.approx(0.5) and not ok["warning"]
    # 결과가 없는 신호와 매수 신호가 아닌 행은 세지 않는다.
    mixed = make([1.0] * 30)
    mixed.loc[0, "outcome_label"] = np.nan
    mixed.loc[1, "buy_signal"] = False
    assert performance_check(mixed, 0.55, config)["n_closed"] == 28


def test_fill_outcomes_uses_label_definition(config: dict[str, Any]) -> None:
    config["tickers"] = ["AAA"]
    prices = {"AAA": make_random_ohlcv(120, seed=5)}
    dates = prices["AAA"].index
    predictions = pd.DataFrame({"date": [dates[50], dates[-1]], "ticker": "AAA", "buy_signal": True})
    out = fill_outcomes(predictions, prices, config)
    # 충분히 지난 날짜는 결과가 채워지고, 마지막 날은 아직 미확정이다.
    assert out.loc[0, "outcome_label"] in (0.0, 1.0)
    assert out.loc[0, "outcome_date"] is not None
    assert np.isnan(out.loc[1, "outcome_label"])
    assert out.loc[1, "outcome_date"] is None
    # 두 번 실행해도 같다.
    pd.testing.assert_frame_equal(out, fill_outcomes(out, prices, config))


def test_feature_labels_are_korean() -> None:
    assert feature_label("ret_20") == "20일 수익률"
    assert feature_label("spy_sma_ratio_200") == "SPY의 200일 이동평균 대비 종가"
    assert feature_label("vix") == "VIX"
    assert format_feature_value("ret_20", 0.0823) == "+8.6%"  # 로그 수익률 → 단순 수익률
    assert format_feature_value("rsi_14", 61.234) == "61.2"
    assert format_feature_value("volume_ratio", 1.5) == "1.50배"
