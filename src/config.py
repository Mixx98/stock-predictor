"""설정 파일(config/config.yaml)을 읽는 모듈."""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any

import yaml

# 저장소 루트(이 파일의 상위 폴더의 상위 폴더)
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = ROOT_DIR / "config" / "config.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """override의 값을 base 위에 재귀적으로 덮어쓴 새 딕셔너리를 반환한다."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: Path | str | None = None, experiment: str | None = None) -> dict[str, Any]:
    """YAML 설정 파일을 읽어서 딕셔너리로 반환한다.

    experiment를 주면 설정의 experiments[experiment] 값을 기본 설정 위에 덮어쓰고,
    결과 파일 이름에 붙일 수 있도록 config["experiment"]에 이름을 기록한다.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    experiments: dict[str, Any] = config.pop("experiments", None) or {}
    config["experiment"] = None
    if experiment:
        if experiment not in experiments:
            raise KeyError(f"설정에 없는 실험입니다: {experiment} (가능한 값: {sorted(experiments)})")
        config = _deep_merge(config, experiments[experiment])
        config["experiment"] = experiment
    return config


def add_experiment_argument(parser: argparse.ArgumentParser) -> None:
    """명령행에 --experiment 옵션을 추가한다."""
    parser.add_argument(
        "--experiment",
        default=None,
        help="config.yaml의 experiments에 정의한 실험 이름(기본 설정 위에 덮어씁니다).",
    )


def output_suffix(config: dict[str, Any]) -> str:
    """결과 파일 이름에 붙일 접미사(기본 실행은 빈 문자열, 실험은 '_이름')."""
    return f"_{config['experiment']}" if config.get("experiment") else ""


def resolve_path(relative: str) -> Path:
    """설정에 적힌 상대 경로를 저장소 루트 기준의 절대 경로로 바꾼다."""
    return ROOT_DIR / relative


def model_tickers(config: dict[str, Any]) -> list[str]:
    """변수·라벨을 만들고 학습에 쓰는 종목 전체(신호 종목 + 학습 전용 종목)."""
    tickers: list[str] = list(config["tickers"])
    tickers.extend(t for t in config.get("train_tickers", []) if t not in tickers)
    return tickers


def all_download_tickers(config: dict[str, Any]) -> list[str]:
    """다운로드 대상 티커 전체(종목, 벤치마크, 시장 지표)를 순서대로 반환한다."""
    tickers: list[str] = model_tickers(config)
    tickers.append(config["benchmark"])
    tickers.extend(config["market_tickers"].values())
    return tickers


def raw_csv_path(config: dict[str, Any], ticker: str) -> Path:
    """티커의 원본 일봉 CSV 경로를 반환한다."""
    return resolve_path(config["paths"]["raw_dir"]) / f"{ticker}.csv"


def setup_logging(level: int = logging.INFO) -> None:
    """콘솔 로그 형식을 설정한다."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
