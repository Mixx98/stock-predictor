"""텔레그램 알림 모듈.

환경 변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID가 모두 설정된 경우에만 동작한다.
직전 실행의 상태(latest.json)와 비교해서 판단이 바뀌었거나 새로운 경고가 생겼을 때만 메시지를 보낸다.
전송에 실패하면 예외를 그대로 올려서 일일 실행이 실패로 끝나게 한다(오류를 숨기지 않는다).
"""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
CHAT_ENV = "TELEGRAM_CHAT_ID"


def decision_changes(previous: dict[str, Any] | None, latest: dict[str, Any]) -> list[str]:
    """직전 실행과 판단이 달라진 종목의 설명 목록.

    직전 기록이 없으면(첫 실행) 유지가 아닌 판단만 알린다.
    """
    lines: list[str] = []
    before_all = (previous or {}).get("tickers", {})
    for ticker, info in latest["tickers"].items():
        before = before_all.get(ticker, {}).get("decision")
        now = info["decision"]
        if before == now:
            continue
        if before is None and now == "유지":
            continue
        prefix = f"{before} → {now}" if before is not None else now
        lines.append(f"{ticker}: {prefix} ({info['decision_note']}), 종가 ${info['close']:,.2f}")
    return lines


def new_alerts(previous: dict[str, Any] | None, latest: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """직전 실행에 없던 경고 문구 목록. 알림 대상 수준(notify.alert_levels)만 포함한다."""
    levels = set(config["notify"]["alert_levels"])
    seen = {a["message"] for a in (previous or {}).get("alerts", [])}
    return [a["message"] for a in latest.get("alerts", []) if a["level"] in levels and a["message"] not in seen]


def build_message(previous: dict[str, Any] | None, latest: dict[str, Any], config: dict[str, Any]) -> str | None:
    """보낼 메시지를 만든다. 알릴 내용이 없으면 None."""
    changes = decision_changes(previous, latest)
    alerts = new_alerts(previous, latest, config)
    if not changes and not alerts:
        return None
    lines = [f"[주식 신호] 기준일 {latest['data_date']}"]
    if changes:
        lines.append("판단 변경")
        lines.extend(f"- {line}" for line in changes)
    if alerts:
        lines.append("새 경고")
        lines.extend(f"- {line}" for line in alerts)
    lines.append("개인 학습용 모델의 출력이며 투자 조언이 아닙니다.")
    return "\n".join(lines)


def send_telegram(text: str, token: str, chat_id: str, config: dict[str, Any]) -> None:
    """텔레그램 Bot API의 sendMessage를 호출한다. 실패하면 예외를 낸다."""
    url = config["notify"]["telegram_api"].format(token=token)
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=float(config["notify"]["timeout_seconds"])) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        # 예외 문구에 토큰이 든 주소가 섞이지 않도록 종류만 남긴다.
        raise RuntimeError(f"텔레그램 전송 실패: {type(exc).__name__}") from None
    if not body.get("ok"):
        raise RuntimeError(f"텔레그램 전송 실패: {body.get('description')}")


def notify(previous: dict[str, Any] | None, latest: dict[str, Any], config: dict[str, Any]) -> bool:
    """필요하면 텔레그램 메시지를 보낸다. 보냈으면 True."""
    token = os.environ.get(TOKEN_ENV)
    chat_id = os.environ.get(CHAT_ENV)
    if not token or not chat_id:
        logger.info("텔레그램 환경 변수가 없어 알림을 건너뜁니다.")
        return False
    message = build_message(previous, latest, config)
    if message is None:
        logger.info("판단 변경이나 새 경고가 없어 알림을 보내지 않습니다.")
        return False
    send_telegram(message, token, chat_id, config)
    logger.info("텔레그램 알림 전송 완료")
    return True
