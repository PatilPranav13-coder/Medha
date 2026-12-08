"""Bounded HTTP adapters; documented contracts, not live-provider verification.

The current official references and explicit unsupported boundaries are recorded in
docs/PROVIDER_CONTRACTS.md. Tests use only httpx.MockTransport and local fixtures.
"""
from __future__ import annotations

import asyncio
import codecs
import json
import os
import re
from threading import Event
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import httpx

from .types import GatewayEvent, GatewayRequest, ProviderError, ProviderProfile
from .security import redact as redact_configured


MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_FRAME_BYTES = 256 * 1024
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_TEXT_CHARS = 256 * 1024
MAX_ARGUMENT_CHARS = 64 * 1024
MAX_TOOL_CALLS = 32
ANTHROPIC_VERSION = "2026-10-21"
_CREDENTIAL = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|gh[opusr]_[A-Za-z0-9_]{12,}|"
    r"github_pat_[A-Za-z0-9_]{12,}|AIza[A-Za-z0-9_-]{20,})"
    r"|\bBearer\s+[^\s\"'`,;<>]{4,}", re.IGNORECASE,
)
_ASSIGNMENT = re.compile(
    r"\b(password|api[_-]?key|access[_-]?token|client[_-]?secret)"
    r"(\s*[:=]\s*[\"']?)([^\s\"'`,;<>]{4,})", re.IGNORECASE,
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?"
    r"(?:-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\Z)"
)


def _redact(value, secret: str = ""):
    if isinstance(value, str):
        if secret:
            value = value.replace(secret, "[REDACTED]")
        value = redact_configured(value)
        value = _PRIVATE_KEY.sub("[REDACTED]", value)
        value = _CREDENTIAL.sub("[REDACTED]", value)
        return _ASSIGNMENT.sub(r"\1\2[REDACTED]", value)
    if isinstance(value, dict):
        return {_redact(str(key), secret): _redact(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    return value


class _TextRedactor:
    """Hold the last lexical token so credentials split across deltas stay private."""

    def __init__(self, secret: str):
        self.secret = secret
        self.known = tuple(value for value in (secret, *(os.getenv(name, "") for name in (
            "MEDHA_AUTH_SECRET", "MEDHA_AI_API_KEY", "MEDHA_OPENALEX_API_KEY", "MEDHA_SEMANTIC_SCHOLAR_API_KEY"
        ))) if value)
        self.pending = ""

    def feed(self, text: str, *, final: bool = False) -> str:
        self.pending += text
        cut = len(self.pending)
        if not final:
            tail = re.search(r"\S+\s*$", self.pending)
            cut = tail.start() if tail else 0
            # Do not release a credential introducer before its value arrives.
            intro = re.search(
                r"\b(?:Bearer\s+|(?:password|api[_-]?key|access[_-]?token|client[_-]?secret)"
                r"\s*[:=]\s*[\"']?)[^\s]*\s*$", self.pending, re.IGNORECASE,
            )
            if intro:
                cut = min(cut, intro.start())
            # A PEM block spans whitespace. Keep it together until it can be
            # removed as a unit instead of leaking its body one line at a time.
            begin = self.pending.find("-----BEGIN")
            if begin >= 0:
                cut = min(cut, begin)
            # Known application secrets may contain whitespace; retain any
            # matching suffix even when the lexical-token boundary is earlier.
            for secret in self.known:
                for size in range(min(len(secret) - 1, len(self.pending)), 0, -1):
                    if self.pending.endswith(secret[:size]):
                        cut = min(cut, len(self.pending) - size)
                        break
        emitted, self.pending = self.pending[:cut], self.pending[cut:]
        return _redact(emitted, self.secret)


def _json(text: str):
    def invalid_constant(_value):
        raise ValueError("nonfinite_json")
    return json.loads(text, parse_constant=invalid_constant)


def _object(value) -> dict:
    if not isinstance(value, dict):
        raise ProviderError("invalid_provider_response")
    return value


def _list(value) -> list:
    if not isinstance(value, list):
        raise ProviderError("invalid_provider_response")
    return value


def _string(value) -> str:
    if not isinstance(value, str):
        raise ProviderError("invalid_provider_response")
    return value


def _tokens(value) -> int:
    if type(value) is not int or value < 0 or value > 100_000_000:
        raise ProviderError("invalid_provider_response")
    return value


def _usage(value, provider: str) -> GatewayEvent | None:
    if value is None:
        return None
    value = _object(value)
    key = "prompt_tokens" if provider == "openai_compat" else "input_tokens"
    output = "completion_tokens" if provider == "openai_compat" else "output_tokens"
    if key not in value or output not in value:
        raise ProviderError("invalid_provider_response")
    input_tokens = _tokens(value[key])
    if provider == "anthropic_messages":
        input_tokens += _tokens(value.get("cache_creation_input_tokens", 0))
        input_tokens += _tokens(value.get("cache_read_input_tokens", 0))
    return GatewayEvent("usage", {"input_tokens": input_tokens, "output_tokens": _tokens(value[output])})


def _tool(call_id, name, arguments) -> GatewayEvent:
    call_id, name = _string(call_id), _string(name)
    if not call_id or len(call_id) > 256 or not name or len(name) > 128:
        raise ProviderError("invalid_provider_response")
    if isinstance(arguments, str):
        if len(arguments) > MAX_ARGUMENT_CHARS:
            raise ProviderError("output_limit_exceeded")
        try:
            parsed = _json(arguments)
            # Preserve invalid/non-object arguments as data for the tool registry.
            if isinstance(parsed, dict):
                arguments = parsed
        except (ValueError, RecursionError):
            pass
    elif not isinstance(arguments, dict):
        raise ProviderError("invalid_provider_response")
    if len(json.dumps(arguments, ensure_ascii=False)) > MAX_ARGUMENT_CHARS:
        raise ProviderError("output_limit_exceeded")
    return GatewayEvent("tool_call", {"id": call_id, "name": name, "arguments": arguments})


def _provider_error(data: dict) -> ProviderError:
    error = data.get("error") or data
    error = error if isinstance(error, dict) else {}
    code = error.get("type") or error.get("code")
    if code in {"overloaded_error", "server_error", "api_error"}:
        return ProviderError("provider_unavailable", True)
    if code in {"rate_limit_error", "rate_limit_exceeded"}:
        return ProviderError("provider_rate_limited", True, 429)
    return ProviderError("provider_error")


def validated_provider_state(value, profile: ProviderProfile) -> dict | None:
    """Allow only bounded Responses continuation data for the same model.

    Reasoning stays opaque: its plaintext content/summary is never retained.
    This is internal run state, not an instruction or a UI event payload.
    """
    if not isinstance(value, dict) or value.get("provider") != "openai_responses" or profile.provider != "openai_responses":
        return None
    if value.get("model") != profile.model:
        return None
    try:
        output = _list(value.get("output"))
        if not output or len(output) > 128:
            return None
        safe_output = []
        has_reasoning = False
        call_ids: set[str] = set()
        for item in output:
            item = _object(item)
            kind = item.get("type")
            clean = {"type": kind}
            if "id" in item:
                item_id = _string(item["id"])
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", item_id):
                    return None
                clean["id"] = item_id
            if kind == "reasoning":
                encrypted = _string(item.get("encrypted_content"))
                if "id" not in clean or not re.fullmatch(r"[A-Za-z0-9_+/=.-]{1,262144}", encrypted):
                    return None
                clean.update(encrypted_content=encrypted, summary=[])
                has_reasoning = True
            elif kind == "message":
                if item.get("role") != "assistant":
                    return None
                clean.update(role="assistant", content=[])
                for part in _list(item.get("content")):
                    part = _object(part)
                    if part.get("type") == "output_text":
                        clean["content"].append({"type": "output_text", "text": _string(part.get("text")), "annotations": []})
                    elif part.get("type") == "refusal":
                        clean["content"].append({"type": "refusal", "refusal": _string(part.get("refusal"))})
                    else:
                        return None
            elif kind == "function_call":
                call = _tool(item.get("call_id"), item.get("name"), item.get("arguments"))
                if call.data["id"] in call_ids or len(call_ids) >= MAX_TOOL_CALLS:
                    return None
                call_ids.add(call.data["id"])
                clean.update(call_id=call.data["id"], name=call.data["name"], arguments=_string(item.get("arguments")))
            else:
                return None
            safe_output.append(clean)
        if not has_reasoning:
            return None
        safe = {"provider": "openai_responses", "model": profile.model, "output": safe_output}
        secret = os.environ.get(profile.api_key_env, "") if profile.api_key_env else ""
        safe = _redact(safe, secret)
        if len(json.dumps(safe, ensure_ascii=False, allow_nan=False).encode()) > 1024 * 1024:
            return None
        return safe
    except (ProviderError, ValueError, TypeError, RecursionError):
        return None


async def _frames(response: httpx.Response) -> AsyncIterator[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    data: list[str] = []
    frame_size = 0
    total = 0
    async for chunk in response.aiter_bytes(chunk_size=4096):
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise ProviderError("output_limit_exceeded")
        buffer += decoder.decode(chunk)
        if len(buffer.encode("utf-8")) > MAX_FRAME_BYTES:
            raise ProviderError("output_limit_exceeded")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.removesuffix("\r")
            if not line:
                if data:
                    yield "\n".join(data)
                data, frame_size = [], 0
            elif line.startswith("data:"):
                fragment = line[5:].removeprefix(" ")
                frame_size += len(fragment.encode("utf-8"))
                if frame_size > MAX_FRAME_BYTES:
                    raise ProviderError("output_limit_exceeded")
                data.append(fragment)
    buffer += decoder.decode(b"", final=True)
    # An unterminated frame must never masquerade as a complete provider response.
    if buffer.strip() or data:
        raise ProviderError("incomplete_provider_stream")


class _Chat:
    def __init__(self):
        self.calls: dict[int, dict] = {}
        self.reason: str | None = None

    def feed(self, data: dict) -> list[GatewayEvent]:
        if "error" in data:
            raise _provider_error(data)
        events = []
        usage = _usage(data.get("usage"), "openai_compat")
        if usage:
            events.append(usage)
        for choice in _list(data.get("choices")):
            choice = _object(choice)
            if choice.get("index", 0) != 0:
                raise ProviderError("invalid_provider_response")
            delta = _object(choice.get("delta", {}))
            if self.reason is not None and (delta or choice.get("finish_reason")):
                raise ProviderError("invalid_provider_response")
            for key in ("content", "refusal"):
                if delta.get(key) is not None:
                    events.append(GatewayEvent("text_delta", {"text": _string(delta[key])}))
            for fragment in _list(delta.get("tool_calls", [])):
                fragment = _object(fragment)
                index = fragment.get("index")
                if type(index) is not int or not 0 <= index < MAX_TOOL_CALLS:
                    raise ProviderError("invalid_provider_response")
                if fragment.get("type") not in {None, "function"}:
                    raise ProviderError("unsupported_provider_output")
                call = self.calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if fragment.get("id") is not None:
                    if call["id"] and call["id"] != fragment["id"]:
                        raise ProviderError("invalid_provider_response")
                    call["id"] = _string(fragment["id"])
                function = _object(fragment.get("function", {}))
                for key in ("name", "arguments"):
                    if function.get(key) is not None:
                        call[key] += _string(function[key])
                        if len(call[key]) > MAX_ARGUMENT_CHARS:
                            raise ProviderError("output_limit_exceeded")
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason not in {"stop", "length", "tool_calls", "content_filter"}:
                    raise ProviderError("unsupported_provider_output")
                self.reason = reason
        return events

    def finish(self) -> list[GatewayEvent]:
        if self.reason is None:
            raise ProviderError("incomplete_provider_stream")
        events = []
        if self.reason == "tool_calls":
            if not self.calls:
                raise ProviderError("invalid_provider_response")
            for _, call in sorted(self.calls.items()):
                events.append(_tool(call["id"], call["name"], call["arguments"]))
            if len({event.data["id"] for event in events}) != len(events):
                raise ProviderError("invalid_provider_response")
        elif self.calls and self.reason == "stop":
            raise ProviderError("invalid_provider_response")
        events.append(GatewayEvent("stop", {"reason": self.reason}))
        return events


def _response_output(data: dict, *, tools: bool = True) -> list[GatewayEvent]:
    events = []
    calls = 0
    for item in _list(data.get("output", [])):
        item = _object(item)
        if item.get("type") == "message":
            for part in _list(item.get("content", [])):
                part = _object(part)
                if part.get("type") == "output_text":
                    events.append(GatewayEvent("text_delta", {"text": _string(part.get("text"))}))
                elif part.get("type") == "refusal":
                    events.append(GatewayEvent("text_delta", {"text": _string(part.get("refusal"))}))
                else:
                    raise ProviderError("unsupported_provider_output")
        elif item.get("type") == "function_call":
            calls += 1
            if calls > MAX_TOOL_CALLS:
                raise ProviderError("output_limit_exceeded")
            if tools:
                events.append(_tool(item.get("call_id"), item.get("name"), item.get("arguments")))
        elif item.get("type") != "reasoning":
            # Provider-hosted tools have not been granted permission by this harness.
            raise ProviderError("unsupported_provider_output")
    return events


class _Responses:
    def __init__(self, profile: ProviderProfile):
        self.profile = profile
        self.calls: dict[str, dict] = {}
        self.text = ""
        self.done = False

    def feed(self, data: dict) -> list[GatewayEvent]:
        kind = data.get("type")
        if kind in {"error", "response.failed"}:
            raise _provider_error(_object(data.get("response", data)))
        if self.done:
            raise ProviderError("invalid_provider_response")
        if kind in {"response.output_text.delta", "response.refusal.delta"}:
            delta = _string(data.get("delta"))
            self.text += delta
            if len(self.text) > MAX_TEXT_CHARS:
                raise ProviderError("output_limit_exceeded")
            return [GatewayEvent("text_delta", {"text": delta})]
        if kind == "response.output_item.added":
            item = _object(data.get("item"))
            if item.get("type") == "function_call":
                item_id = _string(item.get("id"))
                if item_id in self.calls or len(self.calls) >= MAX_TOOL_CALLS:
                    raise ProviderError("invalid_provider_response")
                self.calls[item_id] = {**item, "arguments": _string(item.get("arguments", ""))}
        elif kind in {"response.function_call_arguments.delta", "response.function_call_arguments.done"}:
            call = self.calls.get(data.get("item_id"))
            if call is None:
                raise ProviderError("invalid_provider_response")
            if kind.endswith(".delta"):
                call["arguments"] += _string(data.get("delta"))
            else:
                final = _string(data.get("arguments"))
                if call["arguments"] and call["arguments"] != final:
                    raise ProviderError("invalid_provider_response")
                call["arguments"] = final
            if len(call["arguments"]) > MAX_ARGUMENT_CHARS:
                raise ProviderError("output_limit_exceeded")
        elif kind in {"response.completed", "response.incomplete"}:
            response = _object(data.get("response"))
            complete = kind == "response.completed"
            if response.get("status") != ("completed" if complete else "incomplete"):
                raise ProviderError("invalid_provider_response")
            output = _response_output(response, tools=complete)
            final_text = "".join(event.data["text"] for event in output if event.type == "text_delta")
            if self.text and final_text != self.text:
                raise ProviderError("invalid_provider_response")
            events = [event for event in output if event.type != "text_delta" or not self.text]
            final_calls = {event.data["id"]: event for event in events if event.type == "tool_call"}
            if len(final_calls) != sum(event.type == "tool_call" for event in events):
                raise ProviderError("invalid_provider_response")
            if complete:
                for call in self.calls.values():
                    normalized = _tool(call.get("call_id"), call.get("name"), call.get("arguments"))
                    if normalized != final_calls.get(normalized.data["id"]):
                        raise ProviderError("invalid_provider_response")
            usage = _usage(response.get("usage"), "openai_responses")
            if usage:
                events.append(usage)
            reason = "tool_calls" if final_calls else "stop"
            if not complete:
                detail = _object(response.get("incomplete_details") or {})
                reason = {"max_output_tokens": "length", "content_filter": "content_filter"}.get(detail.get("reason"), "incomplete")
            stop = {"reason": reason}
            if complete and any(item.get("type") == "reasoning" for item in response.get("output", [])):
                state = validated_provider_state({"provider": "openai_responses", "model": self.profile.model,
                                                  "output": response["output"]}, self.profile)
                if state is None:
                    raise ProviderError("unsupported_provider_output")
                stop["provider_state"] = state
            events.append(GatewayEvent("stop", stop))
            self.done = True
            return events
        return []


class _Anthropic:
    def __init__(self):
        self.blocks: dict[int, dict] = {}
        self.usage: dict = {}
        self.reason: str | None = None
        self.started = False
        self.done = False

    def feed(self, data: dict) -> list[GatewayEvent]:
        kind = data.get("type")
        if kind == "error":
            raise _provider_error(data)
        if self.done:
            raise ProviderError("invalid_provider_response")
        if kind == "message_start":
            if self.started:
                raise ProviderError("invalid_provider_response")
            self.started = True
            self.usage.update(_object(_object(data.get("message")).get("usage", {})))
        elif kind == "content_block_start":
            index = data.get("index")
            block = _object(data.get("content_block"))
            if not self.started or type(index) is not int or not 0 <= index < 128 or index in self.blocks:
                raise ProviderError("invalid_provider_response")
            if block.get("type") not in {"text", "tool_use", "thinking", "redacted_thinking"}:
                raise ProviderError("unsupported_provider_output")
            self.blocks[index] = {**block, "arguments": "", "done": False}
            if block.get("type") == "text" and block.get("text"):
                return [GatewayEvent("text_delta", {"text": _string(block["text"])})]
        elif kind == "content_block_delta":
            block = self.blocks.get(data.get("index"))
            delta = _object(data.get("delta"))
            if block is None or block["done"]:
                raise ProviderError("invalid_provider_response")
            if delta.get("type") == "text_delta" and block["type"] == "text":
                return [GatewayEvent("text_delta", {"text": _string(delta.get("text"))})]
            if delta.get("type") == "input_json_delta" and block["type"] == "tool_use":
                block["arguments"] += _string(delta.get("partial_json"))
                if len(block["arguments"]) > MAX_ARGUMENT_CHARS:
                    raise ProviderError("output_limit_exceeded")
            elif block["type"] not in {"thinking", "redacted_thinking"}:
                raise ProviderError("invalid_provider_response")
        elif kind == "content_block_stop":
            block = self.blocks.get(data.get("index"))
            if block is None or block["done"]:
                raise ProviderError("invalid_provider_response")
            block["done"] = True
        elif kind == "message_delta":
            self.reason = _object(data.get("delta")).get("stop_reason") or self.reason
            self.usage.update(_object(data.get("usage", {})))
        elif kind == "message_stop":
            if not self.started or self.reason is None or any(not block["done"] for block in self.blocks.values()):
                raise ProviderError("incomplete_provider_stream")
            reasons = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
                       "max_tokens": "length", "model_context_window_exceeded": "length",
                       "refusal": "content_filter", "pause_turn": "incomplete"}
            if self.reason not in reasons:
                raise ProviderError("unsupported_provider_output")
            events = []
            if self.reason == "tool_use":
                calls = [block for block in self.blocks.values() if block["type"] == "tool_use"]
                if not calls or len(calls) > MAX_TOOL_CALLS:
                    raise ProviderError("invalid_provider_response")
                for block in calls:
                    events.append(_tool(block.get("id"), block.get("name"), block["arguments"] or block.get("input")))
                if len({event.data["id"] for event in events}) != len(events):
                    raise ProviderError("invalid_provider_response")
            usage = _usage(self.usage, "anthropic_messages") if self.usage else None
            if usage:
                events.append(usage)
            events.append(GatewayEvent("stop", {"reason": reasons[self.reason]}))
            self.done = True
            return events
        return []


def _request(profile: ProviderProfile, request: GatewayRequest) -> tuple[str, dict]:
    if type(request.cache_prefix) is not bool:
        raise ProviderError("invalid_gateway_request")
    if type(request.max_output_tokens) is not int or not 1 <= request.max_output_tokens <= profile.max_output_tokens:
        raise ProviderError("invalid_gateway_request")
    if not isinstance(request.messages, list) or not request.messages or not isinstance(request.tools, list):
        raise ProviderError("invalid_gateway_request")
    if request.tools and not profile.supports_tools:
        raise ProviderError("tools_not_supported")
    if len(request.tools) > MAX_TOOL_CALLS or len(request.messages) > 2000:
        raise ProviderError("invalid_gateway_request")
    messages = []
    for message in request.messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "developer", "user", "assistant", "tool"}:
            raise ProviderError("invalid_gateway_request")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderError("invalid_gateway_request")
        clean = {"role": message["role"], "content": content}
        if "provider_state" in message and profile.provider == "openai_responses":
            value = message["provider_state"]
            if message["role"] != "assistant" or not isinstance(value, dict):
                raise ProviderError("invalid_gateway_request")
            if value.get("provider") == profile.provider and value.get("model") == profile.model:
                state = validated_provider_state(value, profile)
                if state is None:
                    raise ProviderError("invalid_gateway_request")
                clean["provider_state"] = state
        if message["role"] == "tool":
            if not isinstance(message.get("tool_call_id"), str) or not message["tool_call_id"]:
                raise ProviderError("invalid_gateway_request")
            clean["tool_call_id"] = message["tool_call_id"]
        if message.get("tool_calls"):
            if message["role"] != "assistant" or not isinstance(message["tool_calls"], list):
                raise ProviderError("invalid_gateway_request")
            clean["tool_calls"] = []
            for call in message["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("function"), dict):
                    raise ProviderError("invalid_gateway_request")
                function = call["function"]
                if not all(isinstance(value, str) and value for value in (call.get("id"), function.get("name"), function.get("arguments"))):
                    raise ProviderError("invalid_gateway_request")
                clean["tool_calls"].append({"id": call["id"], "type": "function", "function": {"name": function["name"], "arguments": function["arguments"]}})
        messages.append(clean)
    tools = []
    for item in request.tools:
        if not isinstance(item, dict) or item.get("type") != "function" or not isinstance(item.get("function"), dict):
            raise ProviderError("invalid_gateway_request")
        function = item["function"]
        if not isinstance(function.get("name"), str) or not isinstance(function.get("parameters"), dict):
            raise ProviderError("invalid_gateway_request")
        clean = {"name": function["name"], "parameters": function["parameters"], "description": function.get("description", "")}
        if "strict" in function:
            if not isinstance(function["strict"], bool):
                raise ProviderError("invalid_gateway_request")
            clean["strict"] = function["strict"]
        tools.append(clean)
    body = {"model": profile.model, "stream": profile.supports_streaming}
    if profile.provider == "openai_compat":
        body.update(messages=messages, max_tokens=request.max_output_tokens)
        if request.response_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "response", "schema": request.response_schema}}
        if profile.supports_streaming:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = [{"type": "function", "function": tool} for tool in tools]
        return "chat/completions", body
    if profile.provider == "openai_responses":
        inputs = []
        for message in messages:
            if "provider_state" in message:
                state_output = message["provider_state"]["output"]
                visible = _response_output({"output": state_output})
                actual_text = "".join(event.data["text"] for event in visible if event.type == "text_delta")
                actual_calls = [event.data for event in visible if event.type == "tool_call"]
                expected_calls = [_tool(call["id"], call["function"]["name"], call["function"]["arguments"]).data
                                  for call in message.get("tool_calls", [])]
                secret = os.environ.get(profile.api_key_env, "") if profile.api_key_env else ""
                if (actual_text != _redact(message["content"] or "", secret)
                        or actual_calls != _redact(expected_calls, secret)):
                    raise ProviderError("invalid_gateway_request")
                inputs.extend(state_output)
                continue
            if message["role"] == "tool":
                inputs.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"] or ""})
                continue
            if message["content"]:
                inputs.append({"role": message["role"], "content": message["content"]})
            for call in message.get("tool_calls", []):
                inputs.append({"type": "function_call", "call_id": call["id"], **call["function"]})
        body.update(input=inputs, max_output_tokens=request.max_output_tokens, store=False,
                    include=["reasoning.encrypted_content"])
        if tools:
            body["tools"] = [{"type": "function", **tool} for tool in tools]
        return "responses", body
    if profile.provider == "anthropic_messages":
        conversation, system = [], []
        for message in messages:
            if message["role"] in {"system", "developer"}:
                if message["content"]:
                    system.append(message["content"])
                continue
            role = "user" if message["role"] == "tool" else message["role"]
            content = []
            if message["role"] == "tool":
                content.append({"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": message["content"] or ""})
            elif message["content"]:
                content.append({"type": "text", "text": message["content"]})
            for call in message.get("tool_calls", []):
                try:
                    arguments = _json(call["function"]["arguments"])
                except (ValueError, RecursionError):
                    raise ProviderError("invalid_gateway_request") from None
                if not isinstance(arguments, dict):
                    raise ProviderError("invalid_gateway_request")
                content.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": arguments})
            if not content:
                raise ProviderError("invalid_gateway_request")
            if conversation and conversation[-1]["role"] == role:
                conversation[-1]["content"].extend(content)
            else:
                conversation.append({"role": role, "content": content})
        if not conversation:
            raise ProviderError("invalid_gateway_request")
        body.update(messages=conversation, max_tokens=request.max_output_tokens)
        if request.cache_prefix:
            body["cache_control"] = {"type": "ephemeral", "ttl": "5m"}
        if system:
            body["system"] = "\n\n".join(system)
        if tools:
            body["tools"] = [{"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]} for tool in tools]
        return "messages", body
    raise ProviderError("unsupported_provider")


def _endpoint(profile: ProviderProfile, suffix: str, secret: str) -> str:
    try:
        parsed = urlsplit(profile.base_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or "\\" in profile.base_url
                or any(ord(char) < 33 for char in profile.base_url)
                or _redact(profile.base_url, secret) != profile.base_url):
            raise ValueError("invalid_profile")
        _ = parsed.port
    except ValueError:
        raise ProviderError("invalid_provider_profile") from None
    base = profile.base_url.rstrip("/")
    if not parsed.path or parsed.path == "/":
        base += "/v1"
    return f"{base}/{suffix}"


class ProviderAdapter:
    """Normalized text/function API; public failures are terminal error events."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        self.transport = transport

    async def stream(self, profile: ProviderProfile, request: GatewayRequest) -> AsyncIterator[GatewayEvent]:
        if profile.provider == "medha_native":
            async for event in self._native(profile, request):
                yield event
            return
        secret = ""
        redactor = _TextRedactor(secret)
        text_count = 0
        try:
            if profile.api_key_env:
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", profile.api_key_env):
                    raise ProviderError("invalid_provider_profile")
                secret = os.environ.get(profile.api_key_env, "")
                if not secret:
                    raise ProviderError("missing_provider_key")
                if len(secret) > 4096 or any(ord(char) < 33 or ord(char) > 126 for char in secret):
                    raise ProviderError("invalid_provider_profile")
            elif profile.provider in {"openai_responses", "anthropic_messages"}:
                raise ProviderError("missing_provider_key")
            redactor = _TextRedactor(secret)
            suffix, body = _request(profile, request)
            url = _endpoint(profile, suffix, secret)
            body = _redact(body, secret)
            encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(encoded) > MAX_REQUEST_BYTES:
                raise ProviderError("invalid_gateway_request")
            headers = {"Content-Type": "application/json", "Accept-Encoding": "identity",
                       "Accept": "text/event-stream" if profile.supports_streaming else "application/json"}
            if secret:
                headers["Authorization"] = f"Bearer {secret}"
            if profile.provider == "anthropic_messages":
                headers["anthropic-version"] = ANTHROPIC_VERSION
            read_timeout = httpx.Timeout(request.timeout_seconds or 60, connect=10)
            async with asyncio.timeout(request.timeout_seconds or 180):
                async with httpx.AsyncClient(transport=self.transport, timeout=read_timeout,
                                            trust_env=False, follow_redirects=False) as client:
                    async with client.stream("POST", url, headers=headers, content=encoded) as response:
                        status = response.status_code
                        if status != 200:
                            if 300 <= status < 400:
                                raise ProviderError("provider_redirect_disallowed", False, status)
                            if status == 429:
                                raise ProviderError("provider_rate_limited", True, status)
                            if status == 408:
                                raise ProviderError("provider_timeout", True, status)
                            if status >= 500:
                                raise ProviderError("provider_unavailable", True, status)
                            raise ProviderError("provider_http_error", False, status)
                        async for event in self._events(profile, response):
                            if event.type == "text_delta":
                                text_count += len(event.data["text"])
                                if text_count > MAX_TEXT_CHARS:
                                    raise ProviderError("output_limit_exceeded")
                                safe = redactor.feed(event.data["text"])
                                if safe:
                                    yield GatewayEvent("text_delta", {"text": safe})
                            else:
                                if event.type == "stop":
                                    safe = redactor.feed("", final=True)
                                    if safe:
                                        yield GatewayEvent("text_delta", {"text": safe})
                                yield GatewayEvent(event.type, _redact(event.data, secret))
        except (httpx.TimeoutException, TimeoutError):
            error = ProviderError("provider_timeout", True)
        except httpx.TransportError:
            error = ProviderError("provider_unavailable", True)
        except ProviderError as issue:
            error = issue
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            error = ProviderError("invalid_provider_response")
        else:
            return
        safe = redactor.feed("", final=True)
        if safe:
            yield GatewayEvent("text_delta", {"text": safe})
        yield error.event()

    async def _native(self, profile: ProviderProfile, request: GatewayRequest) -> AsyncIterator[GatewayEvent]:
        from app.services.native_model import generate_native, native_status

        if profile.base_url or profile.api_key_env or profile.supports_tools or profile.supports_streaming:
            yield ProviderError("invalid_provider_profile").event()
            return
        if request.tools:
            yield ProviderError("tools_not_supported").event()
            return
        if (not 1 <= request.max_output_tokens <= profile.max_output_tokens or not request.messages
                or any(not isinstance(m, dict) or m.get("role") not in {"user", "system", "assistant"}
                       or not isinstance(m.get("content"), str) or set(m) - {"role", "content"}
                       for m in request.messages)):
            yield ProviderError("invalid_gateway_request").event()
            return
        if not native_status()["configured"]:
            yield ProviderError("provider_unavailable").event()
            return
        stopped = Event()
        try:
            answer, inputs, outputs, _ = await asyncio.to_thread(
                generate_native, request.messages, max_new_tokens=request.max_output_tokens, cancelled=stopped.is_set)
            if len(answer) > MAX_TEXT_CHARS:
                raise ProviderError("output_limit_exceeded")
            yield GatewayEvent("text_delta", {"text": redact_configured(answer)})
            yield GatewayEvent("usage", {"input_tokens": inputs, "output_tokens": outputs})
            yield GatewayEvent("stop", {"reason": "stop"})
        except ProviderError as exc:
            yield exc.event()
        except (OSError, ValueError, RuntimeError):
            yield ProviderError("provider_unavailable").event()
        finally:
            stopped.set()

    async def _events(self, profile: ProviderProfile, response: httpx.Response) -> AsyncIterator[GatewayEvent]:
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if profile.supports_streaming:
            if content_type != "text/event-stream":
                raise ProviderError("invalid_provider_response")
            state = _Responses(profile) if profile.provider == "openai_responses" else (
                _Chat() if profile.provider == "openai_compat" else _Anthropic())
            done = False
            async for frame in _frames(response):
                if frame == "[DONE]":
                    if profile.provider != "openai_compat":
                        raise ProviderError("invalid_provider_response")
                    for event in state.finish():
                        yield event
                    done = True
                    break
                for event in state.feed(_object(_json(frame))):
                    yield event
                if getattr(state, "done", False):
                    done = True
                    break
            if not done:
                raise ProviderError("incomplete_provider_stream")
            return
        if content_type != "application/json":
            raise ProviderError("invalid_provider_response")
        payload = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=4096):
            payload.extend(chunk)
            if len(payload) > MAX_RESPONSE_BYTES:
                raise ProviderError("output_limit_exceeded")
        data = _object(_json(payload.decode("utf-8")))
        if "error" in data and data["error"]:
            raise _provider_error(data)
        if profile.provider == "openai_compat":
            state = _Chat()
            choices = _list(data.get("choices"))
            if len(choices) != 1:
                raise ProviderError("invalid_provider_response")
            choice = _object(choices[0])
            message = _object(choice.get("message"))
            delta = {key: value for key, value in message.items() if key in {"content", "refusal"}}
            delta["tool_calls"] = [{**_object(call), "index": i} for i, call in enumerate(_list(message.get("tool_calls", [])))]
            for event in state.feed({"choices": [{"index": 0, "delta": delta, "finish_reason": choice.get("finish_reason")}], "usage": data.get("usage")}):
                yield event
            for event in state.finish():
                yield event
        elif profile.provider == "openai_responses":
            status = data.get("status")
            if status not in {"completed", "incomplete"}:
                raise ProviderError("invalid_provider_response")
            for event in _Responses(profile).feed({"type": f"response.{status}", "response": data}):
                yield event
        else:
            state = _Anthropic()
            state.feed({"type": "message_start", "message": {"usage": data.get("usage", {})}})
            for index, block in enumerate(_list(data.get("content"))):
                for event in state.feed({"type": "content_block_start", "index": index, "content_block": block}):
                    yield event
                state.feed({"type": "content_block_stop", "index": index})
            state.feed({"type": "message_delta", "delta": {"stop_reason": data.get("stop_reason")}, "usage": {}})
            for event in state.feed({"type": "message_stop"}):
                yield event
