"""Reject credential-bearing configuration; scrub known secrets before storage."""
from __future__ import annotations

import os
import re
from urllib.parse import urlsplit

_ENV = re.compile(r"[A-Z][A-Z0-9_]{0,119}\Z")
_CREDENTIAL = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9._~+/=-]{12,}|"
    r"\b(?:sk-|ghp_|github_pat_)[A-Za-z0-9_-]{16,}|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END [^-]*PRIVATE KEY-----)"
)


def validate_endpoint(url: str) -> str:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid model endpoint.") from None
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment or "\\" in url
            or any(ord(char) <= 32 for char in url) or port == 0):
        raise ValueError("Use an operator-approved HTTP(S) endpoint without credentials, query or fragment.")
    return url.rstrip("/")


def validate_env_name(value: str) -> str:
    if value and not _ENV.fullmatch(value):
        raise ValueError("Store a credential environment variable name, never its value.")
    return value


def redact(value: str, credential_envs: tuple[str, ...] = ()) -> str:
    # Do not enumerate arbitrary environment values, which may include ordinary
    # words. Only explicitly declared credentials and credential-shaped text.
    for name in (*credential_envs, "MEDHA_AUTH_SECRET", "MEDHA_AI_API_KEY",
                 "MEDHA_OPENALEX_API_KEY", "MEDHA_SEMANTIC_SCHOLAR_API_KEY"):
        secret = os.getenv(name, "") if name else ""
        if secret:
            value = value.replace(secret, "[REDACTED]")
    return _CREDENTIAL.sub("[REDACTED]", value)


def redact_data(value, credential_envs: tuple[str, ...] = ()):
    if isinstance(value, str):
        return redact(value, credential_envs)
    if isinstance(value, list):
        return [redact_data(item, credential_envs) for item in value]
    if isinstance(value, dict):
        return {redact(str(key), credential_envs): redact_data(item, credential_envs) for key, item in value.items()}
    return value
