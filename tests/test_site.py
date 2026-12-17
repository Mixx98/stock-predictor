"""웹 페이지 생성 테스트: 합성 프로젝트로 일일 실행 뒤 페이지가 만들어지는지,
모든 페이지에 필수 문구와 noindex가 들어가는지, 예상 범위 보간이 맞는지 확인한다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.build_site import DISCLAIMER, build_site, forecast_fan, record_rows
from src.run_daily import run_daily
from tests.test_daily import no_earnings, project  # noqa: F401  (project는 pytest 픽스처)


def test_site_pages_are_generated(project: tuple[dict[str, Any], dict[str, pd.DataFrame]]) -> None:  # noqa: F811
    config, _ = project
    run_daily(config, skip_fetch=True, skip_site=False, earnings_provider=no_earnings)
    site_dir = Path(config["paths"]["site_dir"])
    pages = [site_dir / "index.html"] + [site_dir / "tickers" / f"{t}.html" for t in config["tickers"]]
    for page in pages:
        assert page.exists(), page
        html = page.read_text(encoding="utf-8")
        assert DISCLAIMER in html
        assert '<meta name="robots" content="noindex">' in html
        assert '<meta name="viewport"' in html
        assert "https://" not in html.split("</head>")[0]  # 외부 스크립트·글꼴 없이 동작
    assert (site_dir / config["site"]["plotly_js"]).stat().st_size > 1_000_000

    index = (site_dir / "index.html").read_text(encoding="utf-8")
    for ticker in config["tickers"]:
        assert f'href="tickers/{ticker}.html"' in index
    for heading in ("시장 상황", "경고", "오늘의 신호", "가상 계좌 누적 수익률", "백테스트 요약"):
        assert heading in index
    for column in ("기준 종가", "추천 보유 기간", "목표가", "손절가", "추적 손절가", "추천 투자 금액", "근거 요약"):
        assert column in index

    ticker_page = (site_dir / "tickers" / "AAA.html").read_text(encoding="utf-8")
    for heading in ("예상 범위", "이득 확률의 추이", "보유 기간별 예측", "예측 근거", "예측 기록", "백테스트 결과"):
        assert heading in ticker_page
    assert 'src="../assets/plotly.min.js"' in ticker_page
    assert "chart-price-AAA" in ticker_page

    # 다시 만들어도 같은 결과여야 한다.
    before = {p: p.read_text(encoding="utf-8") for p in pages}
    build_site(config)
    for page in pages:
        assert page.read_text(encoding="utf-8") == before[page]


def test_build_site_requires_daily_output(config: dict[str, Any], tmp_path: Path) -> None:
    config["paths"]["latest"] = str(tmp_path / "latest.json")
    with pytest.raises(FileNotFoundError):
        build_site(config)


def test_forecast_fan_interpolates_from_zero_width() -> None:
    quantiles = {
        "5": {"q10": -0.05, "q25": -0.02, "q50": 0.01, "q75": 0.03, "q90": 0.06},
        "10": {"q10": -0.08, "q25": -0.03, "q50": 0.02, "q75": 0.05, "q90": 0.10},
        "20": {"q10": -0.12, "q25": -0.05, "q50": 0.04, "q75": 0.08, "q90": 0.16},
    }
    fan = forecast_fan(100.0, quantiles, 20)
    assert len(fan) == 21
    # 0일은 오늘 종가이고 폭이 0이다.
    assert np.allclose(fan.loc[0, ["q10", "q25", "q50", "q75", "q90"]].astype(float), 100.0)
    # 5·10·20일에서는 분위수 그대로다.
    assert fan.loc[5, "q10"] == pytest.approx(100.0 * np.exp(-0.05))
    assert fan.loc[10, "q90"] == pytest.approx(100.0 * np.exp(0.10))
    assert fan.loc[20, "q50"] == pytest.approx(100.0 * np.exp(0.04))
    # 그 사이는 로그 수익률의 선형 보간이다(15일 = 10일과 20일의 중간).
    assert fan.loc[15, "q90"] == pytest.approx(100.0 * np.exp(0.13))
    assert (fan["q10"] <= fan["q50"]).all() and (fan["q50"] <= fan["q90"]).all()


def test_record_rows_show_outcomes() -> None:
    records = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "close": [10.0, 11.0, 12.0],
            "p_10": [0.5, 0.6, 0.7],
            "rank": [0.2, 0.95, 0.5],
            "decision": ["유지", "매수", "유지"],
            "target_price": [11.0, 12.0, 13.0],
            "stop_price": [9.0, 10.0, 11.0],
            "outcome_label": [1.0, 0.0, np.nan],
            "outcome_return": [0.03, -0.02, np.nan],
            "model_version": ["v1", "v1", "v1"],
        }
    )
    rows = record_rows(records, primary=10, limit=2)
    assert [r["date"] for r in rows] == ["2024-01-04", "2024-01-03"]  # 최근 기록부터, limit개
    assert rows[0]["outcome"] == "미확정"
    assert rows[1]["outcome"] == "손해"
    assert record_rows(records, 10, 5)[2]["outcome"] == "이득"
