"""Provider-neutral values. Credentials are represented by environment names only."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    id: str
    provider: str
    base_url: str
    model: str
    api_key_env: str = ""
    context_window: int = 8192
    max_output_tokens: int = 1024
    supports_tools: bool = True
    supports_streaming: bool = True


@dataclass(frozen=True, slots=True)
class GatewayRequest:
    messages: list[dict]
    tools: list[dict] = field(default_factory=list)
    max_output_tokens: int = 1024
    cache_prefix: bool = False
    response_schema: dict | None = None
    timeout_seconds: int | None = None


@dataclass(frozen=True, slots=True)
class GatewayEvent:
    type: str
    data: dict = field(default_factory=dict)


class ProviderError(Exception):
    """A stable public code, never an upstream response, URL or exception message."""

    CODES = frozenset({
        "provider_error", "provider_timeout", "provider_rate_limited",
        "provider_unavailable", "provider_http_error", "provider_redirect_disallowed",
        "invalid_provider_response", "incomplete_provider_stream", "output_limit_exceeded",
        "missing_provider_key", "invalid_provider_profile", "invalid_gateway_request",
        "unsupported_provider", "unsupported_provider_output", "tools_not_supported",
    })

    def __init__(self, code: str, retryable: bool = False, status_code: int | None = None):
        self.code = code if code in self.CODES else "provider_error"
        self.retryable = bool(retryable)
        self.status_code = status_code if type(status_code) is int and 100 <= status_code <= 599 else None
        super().__init__(self.code)

    def event(self) -> GatewayEvent:
        return GatewayEvent("error", {
            "code": self.code, "retryable": self.retryable, "status_code": self.status_code,
        })
