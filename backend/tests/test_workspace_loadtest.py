"""A fast fixture verifies which responses the operator's load test can count."""
from __future__ import annotations

import io
import json
from email.message import Message
from urllib.error import HTTPError
from urllib.request import Request
from unittest.mock import Mock

import pytest

from scripts.loadtest import Actor, MODEL, send


class Reply(io.BytesIO):
    def __init__(self, body: bytes, content_type: str) -> None:
        super().__init__(body)
        self.status = 200
        self.headers = Message()
        self.headers["Content-Type"] = content_type


@pytest.mark.parametrize("fault", [None, "other_answer", "missing_done", "wrong_model", "error", "wrong_saved_id", "wrong_history"])
def test_only_completed_and_persisted_per_account_answers_count(fault: str | None) -> None:
    marker = "abcd123400000001"
    prompt = f"Check fixture {marker}."
    expected = f"Fixture {marker}."
    stream = [{"delta": "someone else's answer" if fault == "other_answer" else expected}]
    if fault != "missing_done":
        stream.append({"done": True, "message_id": "record", "model": "unknown" if fault == "wrong_model" else MODEL})
    if fault == "error":
        stream.append({"error": "fixture"})
    history = [{"role": "user", "content": prompt}, {"role": "assistant",
               "id": "other" if fault == "wrong_saved_id" else "record",
               "content": "unrelated answer" if fault == "wrong_history" else expected}]
    responses = [Reply("".join(f"data: {json.dumps(event)}\n\n" for event in stream).encode(), "text/event-stream"),
                 Reply(json.dumps(history).encode(), "application/json")]
    client = Mock()
    client.open.side_effect = responses
    result = send(Actor(client, "https://staging.example/api/conversations/test/messages", marker))
    assert (result.outcome == "saved") == (fault is None)
    assert result.status == 200
    assert result.first_token is not None


def test_overload_keeps_retry_after_with_the_http_status() -> None:
    def reject(request: Request, timeout: float) -> None:
        headers = Message()
        headers["Retry-After"] = "3"
        raise HTTPError(request.full_url, 503, "Busy", headers, None)

    client = Mock()
    client.open.side_effect = reject
    result = send(Actor(client, "https://staging.example/api/conversations/test/messages", "0a" * 8))
    assert (result.status, result.outcome, result.retry_after) == (503, "http_503", "3")
    assert result.first_token is None
