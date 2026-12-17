"""텔레그램 알림 테스트: 판단이 바뀌었거나 새 경고가 있을 때만 메시지를 만들고,
환경 변수가 없으면 아무것도 보내지 않는지 확인한다. 실제 전송은 하지 않는다.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from src import notify as notify_module
from src.notify import build_message, notify


def state(decisions: dict[str, str], alerts: list[tuple[str, str]] | None = None) -> dict[str, Any]:
    return {
        "data_date": "2024-01-02",
        "tickers": {
            t: {"decision": d, "decision_note": "설명", "close": 100.0} for t, d in decisions.items()
        },
        "alerts": [{"type": "x", "level": level, "message": message} for level, message in (alerts or [])],
    }


def test_no_message_when_nothing_changed(config: dict[str, Any]) -> None:
    previous = state({"AAA": "유지", "BBB": "매수"}, [("warning", "경고 1")])
    latest = state({"AAA": "유지", "BBB": "매수"}, [("warning", "경고 1")])
    assert build_message(previous, latest, config) is None


def test_message_on_decision_change(config: dict[str, Any]) -> None:
    previous = state({"AAA": "유지", "BBB": "매수"})
    latest = state({"AAA": "매수", "BBB": "매수"})
    message = build_message(previous, latest, config)
    assert message is not None
    assert "AAA: 유지 → 매수" in message
    assert "BBB" not in message


def test_message_on_new_warning_only(config: dict[str, Any]) -> None:
    previous = state({"AAA": "유지"}, [("warning", "경고 1")])
    latest = state({"AAA": "유지"}, [("warning", "경고 1"), ("warning", "경고 2"), ("info", "참고")])
    message = build_message(previous, latest, config)
    assert message is not None
    assert "경고 2" in message
    assert "경고 1" not in message  # 이미 알린 경고
    assert "참고" not in message  # info 수준은 알리지 않는다


def test_first_run_reports_only_actions(config: dict[str, Any]) -> None:
    latest = state({"AAA": "유지", "BBB": "매수"})
    message = build_message(None, latest, config)
    assert message is not None and "BBB: 매수" in message and "AAA" not in message
    assert build_message(None, state({"AAA": "유지"}), config) is None


def test_notify_skips_without_environment(config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("환경 변수가 없으면 전송하면 안 됩니다.")

    monkeypatch.setattr(notify_module, "send_telegram", fail)
    assert notify(None, state({"AAA": "매수"}), config) is False


def test_notify_sends_once_when_configured(config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"ok": True}).encode("utf-8")

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        sent.append({"url": request.full_url, "data": request.data.decode("utf-8")})
        return FakeResponse()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.setattr(notify_module.urllib.request, "urlopen", fake_urlopen)
    assert notify(state({"AAA": "유지"}), state({"AAA": "매수"}), config) is True
    assert len(sent) == 1
    assert "test-token" in sent[0]["url"] and "chat_id=12345" in sent[0]["data"]
    # 바뀐 것이 없으면 보내지 않는다.
    assert notify(state({"AAA": "매수"}), state({"AAA": "매수"}), config) is False
    assert len(sent) == 1


def test_send_failure_raises_without_token(config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(request: Any, timeout: float) -> None:
        raise OSError(f"연결 실패 {request.full_url}")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.setattr(notify_module.urllib.request, "urlopen", broken)
    with pytest.raises(RuntimeError) as error:
        notify(None, state({"AAA": "매수"}), config)
    assert "secret-token" not in str(error.value)
