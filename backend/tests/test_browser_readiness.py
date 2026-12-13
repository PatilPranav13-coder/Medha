"""Reproduce a slow ChromeDriver startup without networking or a live browser."""
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.error import URLError

import pytest

from scripts import browser_signup as browser


def test_waits_for_driver_before_creating_exactly_one_session(monkeypatch):
    command = Mock(side_effect=[
        URLError("connection refused"), {"ready": False}, {"ready": "false"}, {"ready": True},
        {"sessionId": "test-session"}, None,
    ])
    monkeypatch.setattr(browser, "command", command)
    monkeypatch.setattr(browser, "time", SimpleNamespace(monotonic=lambda: 1, sleep=lambda _: None))
    with browser.Browser() as client:
        assert client.path == "/session/test-session"
    assert command.call_args_list[:4] == [call("GET", "/status")] * 4
    assert command.call_args_list[4].args[:2] == ("POST", "/session")
    assert command.call_args_list[5:] == [call("DELETE", "/session/test-session")]


def test_unavailable_driver_times_out_without_creating_a_session(monkeypatch):
    command = Mock(side_effect=URLError("connection refused"))
    monkeypatch.setattr(browser, "command", command)
    clock = iter((0, 1, 31))
    monkeypatch.setattr(browser, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    with pytest.raises(AssertionError, match="ChromeDriver readiness"), browser.Browser():
        pytest.fail("An unavailable driver cannot create a session.")
    command.assert_called_once_with("GET", "/status")


def test_does_not_retry_failed_session_creation(monkeypatch):
    command = Mock(side_effect=[{"ready": True}, URLError("session creation failed")])
    monkeypatch.setattr(browser, "command", command)
    with pytest.raises(URLError, match="session creation failed"), browser.Browser():
        pytest.fail("The session creation failure should propagate.")
    assert command.call_count == 2
