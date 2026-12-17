"""정적 웹 페이지 생성 모듈.

일일 실행이 만든 파일(data/latest.json, predictions.csv, paper_equity.csv)과
백테스트 요약(reports/backtest_summary.json), 원본 일봉을 읽어서
site/index.html과 site/tickers/{ticker}.html을 만든다.

서버 없이 파일만으로 열리도록 Plotly 스크립트와 아이콘을 site/assets/에 함께 둔다.
이 모듈은 새로운 예측을 만들지 않고, 이미 저장된 값만 보여 준다.

실행: python -m src.build_site
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader, select_autoescape
from plotly.offline import get_plotlyjs

from src.config import load_config, resolve_path, setup_logging
from src.features import load_raw
from src.signals import EXIT_REASON_LABELS, signal_levels

logger = logging.getLogger(__name__)

DISCLAIMER = "이 페이지는 개인 학습용 모델의 출력이며 투자 조언이 아닙니다. 과거 성과는 미래 수익을 보장하지 않습니다."

# 차트 색(화면 표현이며 모델 설정이 아니다). 계열 색은 고정된 순서로 쓴다.
COLOR_BLUE = "#257de0"
COLOR_ORANGE = "#f47230"
COLOR_AQUA = "#00b894"
COLOR_INK = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e7e7e7"
COLOR_AXIS = "#c2c2c2"
BAND_80 = "rgba(37, 125, 224, 0.14)"
BAND_50 = "rgba(37, 125, 224, 0.30)"
FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', 'Malgun Gothic', sans-serif"


# --------------------------------------------------------------------------- 표시 형식


def fmt_pct(value: Any, digits: int = 1, signed: bool = False) -> str:
    """비율(0.123)을 퍼센트 문자열로 바꾼다. 값이 없으면 "–"."""
    if value is None or pd.isna(value):
        return "–"
    return f"{float(value) * 100:{'+' if signed else ''}.{digits}f}%"


def fmt_usd(value: Any) -> str:
    """달러 가격 표시."""
    if value is None or pd.isna(value):
        return "–"
    return f"${float(value):,.2f}"


def fmt_krw(value: Any) -> str:
    """원화 금액을 만 원 단위로 표시."""
    if value is None or pd.isna(value):
        return "–"
    return f"{float(value) / 10000:,.0f}만 원"


def fmt_num(value: Any, digits: int = 2) -> str:
    """일반 숫자 표시."""
    if value is None or pd.isna(value):
        return "–"
    return f"{float(value):,.{digits}f}"


def log_to_simple(value: float) -> float:
    """로그 수익률을 단순 수익률로 바꾼다."""
    return float(np.exp(value) - 1.0)


# --------------------------------------------------------------------------- 입력 읽기


def load_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """웹 페이지에 필요한 파일을 읽는다. latest.json이 없으면 오류를 낸다."""
    paths = config["paths"]
    latest_path = resolve_path(paths["latest"])
    if not latest_path.exists():
        raise FileNotFoundError(f"{latest_path}가 없습니다. 먼저 python -m src.run_daily를 실행하세요.")
    with open(latest_path, encoding="utf-8") as f:
        latest: dict[str, Any] = json.load(f)

    predictions_path = resolve_path(paths["predictions"])
    predictions = (
        pd.read_csv(predictions_path, parse_dates=["date"]) if predictions_path.exists() else pd.DataFrame()
    )
    equity_path = resolve_path(paths["paper_equity"])
    equity = pd.read_csv(equity_path, parse_dates=["date"]) if equity_path.exists() else pd.DataFrame()

    summary_path = resolve_path(paths["reports_dir"]) / config["site"]["backtest_summary"]
    backtest: dict[str, Any] | None = None
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            backtest = json.load(f)
    else:
        logger.warning("백테스트 요약 파일이 없습니다: %s (해당 영역은 비워 둡니다)", summary_path)
    return {"latest": latest, "predictions": predictions, "equity": equity, "backtest": backtest}


# --------------------------------------------------------------------------- 차트


def base_layout(height: int) -> dict[str, Any]:
    """모든 차트가 함께 쓰는 배치."""
    axis = {
        "gridcolor": COLOR_GRID,
        "linecolor": COLOR_AXIS,
        "zeroline": False,
        "tickfont": {"color": COLOR_MUTED, "size": 12},
        "title": {"font": {"color": COLOR_MUTED, "size": 12}},
    }
    return {
        "height": height,
        "margin": {"l": 56, "r": 16, "t": 36, "b": 40},
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "font": {"family": FONT_FAMILY, "color": COLOR_INK, "size": 13},
        "hovermode": "x unified",
        "legend": {"orientation": "h", "traceorder": "normal", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0,
                   "font": {"color": COLOR_MUTED, "size": 12}},
        "xaxis": {**axis, "showgrid": False, "tickformat": "%Y-%m", "hoverformat": "%Y-%m-%d"},
        "yaxis": dict(axis),
    }


def figure_html(fig: go.Figure, div_id: str) -> str:
    """Plotly 그림을 페이지에 넣을 HTML 조각으로 바꾼다(스크립트는 페이지가 따로 불러온다)."""
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={"displayModeBar": False, "responsive": True},
    )


def equity_chart(equity: pd.DataFrame) -> str | None:
    """가상 계좌와 SPY의 누적 수익률 그래프. 기록이 이틀 미만이면 None."""
    if len(equity) < 2:
        return None
    fig = go.Figure()
    for column, name, color in (("account", "가상 계좌", COLOR_BLUE), ("spy", "SPY 매수 후 보유", COLOR_ORANGE)):
        fig.add_trace(
            go.Scatter(
                x=equity["date"], y=equity[column] - 1.0, name=name, mode="lines",
                line={"color": color, "width": 2}, hovertemplate="%{y:+.1%}",
            )
        )
    layout = base_layout(340)
    layout["yaxis"]["tickformat"] = "+.1%"
    if (equity["date"].iloc[-1] - equity["date"].iloc[0]).days < 90:
        # 기록이 짧을 때는 날짜 단위 눈금을 쓴다(월 단위 눈금이 같은 글자로 반복되지 않게).
        layout["xaxis"]["tickformat"] = "%m-%d"
        if len(equity) <= 10:
            layout["xaxis"]["tickmode"] = "array"
            layout["xaxis"]["tickvals"] = [d.strftime("%Y-%m-%d") for d in equity["date"]]
            pad = pd.Timedelta(hours=6)  # 양 끝 날짜의 눈금이 잘리지 않게 여백을 둔다
            layout["xaxis"]["range"] = [
                (equity["date"].iloc[0] - pad).isoformat(), (equity["date"].iloc[-1] + pad).isoformat()
            ]
        else:
            layout["xaxis"]["dtick"] = 7 * 24 * 60 * 60 * 1000  # 일주일(밀리초)
    layout["yaxis"]["zeroline"] = True
    layout["yaxis"]["zerolinecolor"] = COLOR_AXIS
    fig.update_layout(**layout)
    return figure_html(fig, "chart-equity")


def forecast_fan(close: float, quantiles: dict[str, dict[str, float]], forecast_days: int) -> pd.DataFrame:
    """예상 범위: 0일(오늘 종가, 폭 0)과 각 horizon의 분위수를 선형 보간해서 가격으로 바꾼다.

    quantiles는 {"5": {"q10": 로그 수익률, ...}, ...} 형태다. 반환 표의 행은 0~forecast_days일이다.
    """
    horizons = sorted(int(h) for h in quantiles if int(h) <= forecast_days)
    days = np.arange(0, forecast_days + 1)
    names = list(quantiles[str(horizons[0])].keys())
    fan = pd.DataFrame({"day": days})
    for name in names:
        knots_x = [0] + horizons
        knots_y = [0.0] + [float(quantiles[str(h)][name]) for h in horizons]
        fan[name] = close * np.exp(np.interp(days, knots_x, knots_y))
    return fan


def price_chart(
    ticker: str,
    prices: pd.DataFrame,
    info: dict[str, Any],
    records: pd.DataFrame,
    data_date: pd.Timestamp,
    config: dict[str, Any],
) -> str:
    """최근 1년 종가, 과거 매수·매도 신호, 향후 예상 범위(80%·50% 띠, 중앙값, 목표가·손절가)."""
    site = config["site"]
    history = prices[prices.index <= data_date].tail(int(site["price_history_days"]))
    forecast_days = int(site["forecast_days"])
    fan = forecast_fan(float(info["close"]), info["quantiles"], forecast_days)
    # 미래 날짜는 주말만 제외한 영업일로 놓는다(휴장일은 고려하지 않음).
    future = pd.bdate_range(start=data_date, periods=forecast_days + 1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=history.index, y=history["close"], name="종가", mode="lines",
                   line={"color": COLOR_BLUE, "width": 2}, hovertemplate="$%{y:,.2f}")
    )
    bands = (("q10", "q90", BAND_80, "80% 범위"), ("q25", "q75", BAND_50, "50% 범위"))
    for low, high, color, name in bands:
        if low not in fan or high not in fan:
            continue
        fig.add_trace(
            go.Scatter(x=future, y=fan[low], mode="lines", line={"width": 0}, showlegend=False,
                       hovertemplate=f"{name} 하단 $%{{y:,.2f}}<extra></extra>")
        )
        fig.add_trace(
            go.Scatter(x=future, y=fan[high], mode="lines", line={"width": 0}, fill="tonexty",
                       fillcolor=color, name=name,
                       hovertemplate=f"{name} 상단 $%{{y:,.2f}}<extra></extra>")
        )
    fig.add_trace(
        go.Scatter(x=future, y=fan["q50"], name="중앙값", mode="lines",
                   line={"color": COLOR_BLUE, "width": 2, "dash": "dot"}, hovertemplate="$%{y:,.2f}")
    )
    for key, label, dash, anchor in (("target_price", "목표가", "dash", "bottom"), ("stop_price", "손절가", "dashdot", "top")):
        value = info.get(key)
        if value is None:
            continue
        fig.add_trace(
            go.Scatter(x=[future[0], future[-1]], y=[value, value], mode="lines", showlegend=False,
                       line={"color": COLOR_MUTED, "width": 1.5, "dash": dash},
                       hovertemplate=f"{label} $%{{y:,.2f}}<extra></extra>")
        )
        fig.add_annotation(x=future[-1], y=value, text=f"{label} {fmt_usd(value)}", showarrow=False,
                           xanchor="right", yanchor=anchor, font={"color": COLOR_MUTED, "size": 12})

    if not records.empty:
        shown = records[records["date"] >= history.index[0]]
        markers = (("매수", "매수 신호", "triangle-up", COLOR_AQUA), ("매도", "매도 신호", "triangle-down", COLOR_ORANGE))
        for decision, name, symbol, color in markers:
            rows = shown[shown["decision"] == decision]
            if rows.empty:
                continue
            fig.add_trace(
                go.Scatter(x=rows["date"], y=rows["close"], name=name, mode="markers",
                           marker={"symbol": symbol, "size": 12, "color": color,
                                   "line": {"color": "#ffffff", "width": 2}},
                           hovertemplate=f"{name} $%{{y:,.2f}}<extra></extra>")
            )

    layout = base_layout(420)
    layout["yaxis"]["tickprefix"] = "$"
    layout["yaxis"]["tickformat"] = ",.0f"
    fig.update_layout(**layout)
    fig.add_vline(x=data_date, line={"color": COLOR_AXIS, "width": 1})
    return figure_html(fig, f"chart-price-{ticker}")


def level_line(fig: go.Figure, value: float, text: str) -> None:
    """기준선(매수·매도 기준)을 그리고 이름을 붙인다."""
    fig.add_hline(y=value, line={"color": COLOR_MUTED, "width": 1, "dash": "dash"})
    fig.add_annotation(x=0, xref="paper", y=value, text=text, showarrow=False, xanchor="left",
                       yanchor="bottom", font={"color": COLOR_MUTED, "size": 12})


def trend_chart(
    ticker: str, history: dict[str, list[Any]], column: str, name: str, levels: tuple[float, float] | None
) -> str | None:
    """이득 확률 또는 순위의 추이. 값이 없으면 None."""
    series = pd.Series(history.get(column, []), index=pd.to_datetime(history.get("date", [])), dtype=float).dropna()
    if series.empty:
        return None
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=series.index, y=series.to_numpy(), name=name, mode="lines",
                   line={"color": COLOR_BLUE, "width": 2}, hovertemplate="%{y:.1%}")
    )
    layout = base_layout(260)
    layout["yaxis"]["tickformat"] = ".0%"
    layout["showlegend"] = False
    if levels is not None:
        layout["yaxis"]["range"] = [0.0, 1.02]
    fig.update_layout(**layout)
    if levels is not None:
        level_line(fig, levels[0], f"매수 기준 {levels[0]:.0%}")
        level_line(fig, levels[1], f"매도 기준 {levels[1]:.0%}")
    return figure_html(fig, f"chart-{column}-{ticker}")


# --------------------------------------------------------------------------- 표에 넣을 값


def market_view(market: dict[str, Any]) -> dict[str, Any]:
    """시장 상황 영역에 넣을 문구."""
    gap = None
    if market.get("spy_sma"):
        gap = market["spy_close"] / market["spy_sma"] - 1.0
    return {
        **market,
        "spy_gap": gap,
        "spy_relation": "위" if market.get("spy_above_sma") else "아래",
    }


def horizon_rows(info: dict[str, Any], rec_horizon: int) -> list[dict[str, Any]]:
    """보유 기간별 표: 확률과 예상 수익률 범위(단순 수익률)."""
    rows: list[dict[str, Any]] = []
    for horizon, prob in info["probs"].items():
        q = {name: log_to_simple(value) for name, value in info["quantiles"][horizon].items()}
        rows.append({"horizon": int(horizon), "prob": prob, "recommended": int(horizon) == int(rec_horizon), **q})
    return sorted(rows, key=lambda r: r["horizon"])


def record_rows(records: pd.DataFrame, primary: int, limit: int) -> list[dict[str, Any]]:
    """예측 기록 표: 최근 기록부터, 결과가 확정된 행에는 실제 결과를 함께 넣는다."""
    if records.empty:
        return []
    rows: list[dict[str, Any]] = []
    for _, r in records.sort_values("date", ascending=False).head(limit).iterrows():
        label = r.get("outcome_label")
        outcome = "미확정" if pd.isna(label) else ("이득" if int(label) == 1 else "손해")
        rows.append(
            {
                "date": r["date"].date().isoformat(),
                "close": r["close"],
                "prob": r.get(f"p_{primary}"),
                "rank": r.get("rank"),
                "decision": r["decision"],
                "target_price": r.get("target_price"),
                "stop_price": r.get("stop_price"),
                "outcome": outcome,
                "outcome_return": r.get("outcome_return"),
                "model_version": r.get("model_version"),
            }
        )
    return rows


def backtest_ticker_view(backtest: dict[str, Any] | None, ticker: str) -> dict[str, Any] | None:
    """종목별 백테스트 결과(청산 사유는 한국어 이름으로)."""
    if backtest is None or ticker not in backtest.get("tickers", {}):
        return None
    data = backtest["tickers"][ticker]
    reasons = [
        {"label": EXIT_REASON_LABELS.get(key, key), "share": share}
        for key, share in data.get("exit_reasons", {}).items()
        if share > 0
    ]
    return {**data, "exit_reason_rows": reasons}


# --------------------------------------------------------------------------- 페이지 생성


def make_environment(config: dict[str, Any]) -> Environment:
    """Jinja2 환경과 표시 형식 필터."""
    env = Environment(
        loader=FileSystemLoader(str(resolve_path(config["paths"]["templates_dir"]))),
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters.update({"pct": fmt_pct, "usd": fmt_usd, "krw": fmt_krw, "num": fmt_num})
    return env


def build_site(config: dict[str, Any]) -> list[Path]:
    """site/index.html과 site/tickers/{ticker}.html을 만들고 만든 파일 목록을 반환한다."""
    inputs = load_inputs(config)
    latest: dict[str, Any] = inputs["latest"]
    predictions: pd.DataFrame = inputs["predictions"]
    backtest: dict[str, Any] | None = inputs["backtest"]
    tickers: list[str] = [t for t in config["tickers"] if t in latest["tickers"]]
    missing = [t for t in config["tickers"] if t not in latest["tickers"]]
    if missing:
        raise RuntimeError(f"latest.json에 없는 종목: {missing}. run_daily를 다시 실행하세요.")
    primary = int(config["primary_horizon"])
    data_date = pd.Timestamp(latest["data_date"])
    mode: str = latest["signal_mode"]
    buy_level, sell_level = signal_levels(config)

    site_dir = resolve_path(config["paths"]["site_dir"])
    (site_dir / "tickers").mkdir(parents=True, exist_ok=True)
    plotly_rel: str = config["site"]["plotly_js"]
    plotly_path = site_dir / plotly_rel
    plotly_path.parent.mkdir(parents=True, exist_ok=True)
    plotly_path.write_text(get_plotlyjs(), encoding="utf-8")
    # 웹 페이지 아이콘(브라우저 탭과 머리말에 함께 쓴다)
    favicon_rel: str = config["site"]["favicon"]
    favicon_path = site_dir / favicon_rel
    favicon_path.parent.mkdir(parents=True, exist_ok=True)
    favicon_source = resolve_path(config["paths"]["templates_dir"]) / Path(favicon_rel).name
    favicon_path.write_bytes(favicon_source.read_bytes())

    env = make_environment(config)
    common = {
        "disclaimer": DISCLAIMER,
        "latest": latest,
        "primary": primary,
        "mode": mode,
        "buy_level": buy_level,
        "sell_level": sell_level,
        "tickers": tickers,
        "plotly_js": plotly_rel,
        "favicon": favicon_rel,
        "names": config["site"].get("ticker_names") or {},  # 종목 기호 옆에 붙일 회사 이름(없으면 생략)
        "risk": config["risk"],
        "backtest": backtest,
        "rank_window": int(config["signal"]["rank_window"]),
    }
    written: list[Path] = []

    # 첫 페이지
    signal_rows = [
        {"ticker": t, **latest["tickers"][t], "prob": latest["tickers"][t]["probs"][str(primary)]} for t in tickers
    ]
    equity: pd.DataFrame = inputs["equity"]
    index_html = env.get_template("index.html").render(
        **common,
        root="",
        market=market_view(latest["market"]),
        signal_rows=signal_rows,
        equity_chart=equity_chart(equity),
        equity_start=equity["date"].iloc[0].date().isoformat() if len(equity) else None,
        equity_last=equity.iloc[-1].to_dict() if len(equity) else None,
    )
    index_path = site_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    written.append(index_path)

    # 종목 페이지
    for ticker in tickers:
        info = latest["tickers"][ticker]
        records = predictions[predictions["ticker"] == ticker] if not predictions.empty else predictions
        prices = load_raw(config, ticker)
        page = env.get_template("ticker.html").render(
            **common,
            root="../",
            ticker=ticker,
            info=info,
            prob=info["probs"][str(primary)],
            price_chart=price_chart(ticker, prices, info, records, data_date, config),
            prob_chart=trend_chart(ticker, info["history"], "prob", f"{primary}일 이득 확률",
                                   (buy_level, sell_level) if mode == "threshold" else None),
            rank_chart=trend_chart(ticker, info["history"], "rank", "순위", (buy_level, sell_level))
            if mode == "rank" else None,
            horizon_rows=horizon_rows(info, info["rec_horizon"]),
            record_rows=record_rows(records, primary, int(config["site"]["record_rows"])),
            backtest_ticker=backtest_ticker_view(backtest, ticker),
        )
        path = site_dir / "tickers" / f"{ticker}.html"
        path.write_text(page, encoding="utf-8")
        written.append(path)

    logger.info("웹 페이지 %d개 생성: %s", len(written), site_dir)
    return written


def main() -> None:
    """명령행 진입점: python -m src.build_site"""
    setup_logging()
    build_site(load_config())


if __name__ == "__main__":
    main()
