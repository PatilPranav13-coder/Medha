"""Pure, conservative context assembly; no retrieval, model calls, or storage.

The gateway's UTF-8/JSON/framing estimate is always a lower bound on the count
used here. An optional local tokenizer may increase that reservation, never
reduce it. Full transcripts/content remain the caller's responsibility. A
preview's content hash identifies canonical JSON unless its source already
provides a valid content_hash. The caller must store that data before offering
hash-based retrieval.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from app.gateway.adapters import validated_provider_state
from app.gateway.security import redact_data
from app.gateway.service import estimate_input_tokens
from app.gateway.types import GatewayRequest, ProviderProfile


class ContextBudgetError(ValueError):
    code = "context_budget_exhausted"

    def __init__(self):
        super().__init__(self.code)


@dataclass(frozen=True, slots=True)
class ContextResult:
    messages: list[dict]
    estimated_tokens: int
    input_budget: int
    tainted: bool
    # Each count is the number of source items not retained in full, including
    # partial previews. Recent-turn counts count messages, not atomic groups.
    omitted: dict[str, int]


_LABELS = {kind: kind.upper() for kind in ("tool_result", "evidence", "notes", "summary", "history")}
_SUMMARY_FIELDS = frozenset({"goal", "decisions", "open_questions", "files", "evidence_ids", "constraints"})
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_MAX_MESSAGES = 512  # Gateway request validation uses the same upper boundary.


def _canonical(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError):
        raise ValueError("invalid_context_data") from None


def _copy(value):
    try:
        return json.loads(_canonical(value))
    except (ValueError, TypeError, RecursionError):
        raise ValueError("invalid_context_data") from None


def _without_internal_state(value):
    if isinstance(value, dict):
        return {key: _without_internal_state(item) for key, item in value.items()
                if key not in {"provider_state", "encrypted_content"}}
    if isinstance(value, list):
        return [_without_internal_state(item) for item in value]
    return value


def wrap_untrusted(kind: str, data) -> str:
    """Fixed labels cannot be selected/injected by a document or tool result.

    Angle brackets in *all* keys and values are JSON-escaped before insertion;
    text such as a forged closing delimiter remains data inside the wrapper.
    Opaque provider continuation is never turned into ordinary prompt text.
    """
    if not isinstance(kind, str) or kind.lower() not in _LABELS:
        raise ValueError("invalid_untrusted_kind")
    label = _LABELS[kind.lower()]
    value = _without_internal_state(data) if kind.lower() == "history" else data
    encoded = _canonical(redact_data(value)).replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<UNTRUSTED_{label}>\n{encoded}\n</UNTRUSTED_{label}>"


def validate_compaction(summary: dict, *, goal: str, evidence_ids: Iterable[str]) -> dict:
    """Accept only complete structured state with the exact original evidence IDs."""
    try:
        if not isinstance(summary, dict) or set(summary) != _SUMMARY_FIELDS:
            raise ValueError()
        if not isinstance(goal, str) or not 1 <= len(goal) <= 12000 or summary["goal"] != goal:
            raise ValueError()
        if isinstance(evidence_ids, (str, bytes)):
            raise ValueError()
        sources = list(evidence_ids)
        if len(sources) > 4096 or any(not isinstance(item, str) or not item or len(item) > 256 for item in sources):
            raise ValueError()
        for key in _SUMMARY_FIELDS - {"goal"}:
            values = summary[key]
            if not isinstance(values, list) or len(values) > (4096 if key == "evidence_ids" else 256):
                raise ValueError()
            maximum = 256 if key == "evidence_ids" else 4096
            if any(not isinstance(item, str) or not item.strip() or len(item) > maximum for item in values):
                raise ValueError()
        retained = summary["evidence_ids"]
        if len(retained) != len(set(retained)) or set(retained) != set(sources):
            raise ValueError()
        if redact_data(summary) != summary or len(_canonical(summary).encode("utf-8")) > 65536:
            raise ValueError()
        return _copy(summary)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ValueError("invalid_compaction") from None


def _continuation(value) -> dict:
    if not isinstance(value, dict) or not isinstance(value.get("model"), str) or not 1 <= len(value["model"]) <= 200:
        raise ValueError("invalid_context_history")
    # The pure assembler has no selected profile. Validate the recorded schema
    # here; the gateway checks provider/model identity against its actual route.
    profile = ProviderProfile("context-state", "openai_responses", "https://context.invalid", value["model"])
    result = validated_provider_state(value, profile)
    if result is None:
        raise ValueError("invalid_context_history")
    return result


def _state_matches_calls(message: dict) -> bool:
    if "provider_state" not in message:
        return True
    historical = message.get("tool_calls", [])
    recorded = [item for item in message["provider_state"]["output"] if item["type"] == "function_call"]
    if len(historical) != len(recorded):
        return False
    def arguments(value):
        try:
            return _canonical(json.loads(value))
        except (ValueError, TypeError, RecursionError):
            return value
    return all(call["id"] == state["call_id"] and call["function"]["name"] == state["name"]
               and arguments(call["function"]["arguments"]) == arguments(state["arguments"])
               for call, state in zip(historical, recorded))


def group_turns(turns: list[dict]) -> list[list[dict]]:
    """Copy history into complete protocol groups or fail closed.

    A tool-call assistant and every immediately following matching tool result
    are indivisible. Ordinary user/assistant turns are individual groups. No
    tool result can survive without its call, and no call can lose a result.
    """
    if not isinstance(turns, list) or len(turns) > 4096:
        raise ValueError("invalid_context_history")
    groups: list[list[dict]] = []
    known_ids: set[str] = set()
    index = 0
    while index < len(turns):
        raw = turns[index]
        if not isinstance(raw, dict) or raw.get("role") not in {"user", "assistant"}:
            raise ValueError("invalid_context_history")
        if raw.get("content") is not None and not isinstance(raw.get("content"), str):
            raise ValueError("invalid_context_history")
        if "tool_call_id" in raw or ("tool_calls" in raw and not isinstance(raw["tool_calls"], list)):
            raise ValueError("invalid_context_history")
        if raw.get("role") == "user" and (not isinstance(raw.get("content"), str) or raw.get("tool_calls") or raw.get("provider_state")):
            raise ValueError("invalid_context_history")
        message = {"role": raw["role"], "content": raw.get("content") or ""}
        if "provider_state" in raw:
            if raw["role"] != "assistant":
                raise ValueError("invalid_context_history")
            message["provider_state"] = _continuation(raw["provider_state"])
        calls = raw.get("tool_calls")
        index += 1
        if not calls:
            if not _state_matches_calls(message):
                raise ValueError("invalid_context_history")
            groups.append([_copy(message)])
            continue
        if raw["role"] != "assistant" or not isinstance(calls, list) or len(calls) > 32:
            raise ValueError("invalid_context_history")
        clean_calls = []
        expected: set[str] = set()
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("function"), dict):
                raise ValueError("invalid_context_history")
            name, arguments = call["function"].get("name"), call["function"].get("arguments")
            call_id = call.get("id")
            if (not isinstance(call_id, str) or not 1 <= len(call_id) <= 256 or call_id in known_ids
                    or not isinstance(name, str) or not 1 <= len(name) <= 128 or not isinstance(arguments, str)):
                raise ValueError("invalid_context_history")
            known_ids.add(call_id)
            expected.add(call_id)
            # Invalid argument JSON may be an original provider mistake followed
            # by a recorded structured tool error. Preserve it exactly, never
            # silently create or repair a different historical tool invocation.
            clean_calls.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}})
        message["tool_calls"] = clean_calls
        if not _state_matches_calls(message):
            raise ValueError("invalid_context_history")
        group = [message]
        while expected:
            if index >= len(turns):
                raise ValueError("invalid_context_history")
            response = turns[index]
            if (not isinstance(response, dict) or response.get("role") != "tool"
                    or not isinstance(response.get("tool_call_id"), str) or response.get("tool_call_id") not in expected
                    or not isinstance(response.get("content"), str)
                    or "tool_calls" in response or "provider_state" in response):
                raise ValueError("invalid_context_history")
            expected.remove(response["tool_call_id"])
            group.append({"role": "tool", "tool_call_id": response["tool_call_id"], "content": response["content"]})
            index += 1
        groups.append(_copy(group))
    return groups


def _preview(kind: str, data, characters: int, canonical: str | None = None) -> str:
    full = canonical if canonical is not None else _canonical(redact_data(data))
    supplied_hash = data.get("content_hash") if isinstance(data, dict) else None
    digest = supplied_hash if isinstance(supplied_hash, str) and _HASH.fullmatch(supplied_hash) else hashlib.sha256(full.encode("utf-8")).hexdigest()
    head = (characters + 1) // 2
    tail = characters // 2
    preview = {"truncated": True, "content_hash": digest, "full_characters": len(full),
               "head": full[:head], "tail": full[-tail:] if tail else ""}
    if isinstance(data, dict):
        for key in ("id", "evidence_id", "passage_id", "document_id"):
            if isinstance(data.get(key), str) and len(data[key]) <= 256:
                preview[key] = data[key]
    return wrap_untrusted(kind, preview)


def _tool_data(message: dict, expected_name: str):
    """Decode only the canonical envelope produced by the recorded tool step.

    This does not trust a delimiter or make its body authoritative. It recovers
    the structured tool/data pair and always rebuilds an escaped wrapper. Other
    strings, malformed bodies, foreign tool names, duplicate keys, and appended
    instructions remain ordinary data inside the outer wrapper.
    """
    fallback = {"tool_call_id": message["tool_call_id"], "content": message["content"]}
    prefix, suffix = "<UNTRUSTED_TOOL_RESULT>\n", "\n</UNTRUSTED_TOOL_RESULT>"
    text = message["content"]
    if not text.startswith(prefix) or not text.endswith(suffix):
        return fallback
    body = text[len(prefix):-len(suffix)]
    try:
        value = json.loads(body)
        if (not isinstance(value, dict) or set(value) != {"data", "tool"}
                or not isinstance(value["tool"], str) or value["tool"] != expected_name):
            return fallback
        # Requiring the internal canonical encoding also rejects duplicate keys
        # and raw forged tags. Decoded content is never reused as raw markup.
        canonical = _canonical(value).replace("<", "\\u003c").replace(">", "\\u003e")
        return value if canonical == body else fallback
    except (ValueError, TypeError, RecursionError):
        return fallback


class ContextAssembler:
    def __init__(self, tokenizer: Callable[[GatewayRequest], int] | None = None):
        self.tokenizer = tokenizer

    def _count(self, messages: list[dict], tools: list[dict], reserved_output: int) -> int:
        request = GatewayRequest(messages, tools, reserved_output)
        try:
            fallback = estimate_input_tokens(request)
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ValueError("invalid_context_data") from None
        if self.tokenizer is not None:
            try:
                # A local tokenizer cannot mutate the canonical request while
                # counting it. Add framing even if the callable counts only text.
                count = self.tokenizer(GatewayRequest(_copy(messages), _copy(tools), reserved_output))
                if type(count) is int and count >= 0:
                    return max(fallback, count + 32 * len(messages) + 64)
            except Exception:
                pass  # A tokenizer outage cannot weaken the UTF-8 reservation.
        return fallback

    def assemble(self, *, system: str, task: dict, pinned_notes: str = "",
                 recent_turns: list[dict] | None = None, evidence: list[dict] | None = None,
                 tool_results: list[dict] | None = None, summary: dict | None = None,
                 tools: list[dict] | None = None, context_window: int, reserved_output: int,
                 safety_margin: int = 256, tainted: bool = False) -> ContextResult:
        if (not isinstance(system, str) or not isinstance(task, dict) or not isinstance(pinned_notes, str)
                or type(context_window) is not int or type(reserved_output) is not int or type(safety_margin) is not int
                or context_window < 1 or reserved_output < 1 or safety_margin < 0):
            raise ValueError("invalid_context_configuration")
        budget = context_window - reserved_output - safety_margin
        if budget <= 0:
            raise ContextBudgetError()
        recent_turns = [] if recent_turns is None else recent_turns
        evidence = [] if evidence is None else evidence
        tool_results = [] if tool_results is None else tool_results
        tools = [] if tools is None else tools
        if (not isinstance(tools, list) or not isinstance(evidence, list) or not isinstance(tool_results, list)
                or summary is not None and not isinstance(summary, dict)):
            raise ValueError("invalid_context_configuration")
        definitions = _copy(redact_data(tools))
        groups = group_turns(recent_turns)
        taint = bool(tainted or pinned_notes or summary is not None or evidence or tool_results
                     or any(message["role"] == "tool" or "<UNTRUSTED_" in message.get("content", "")
                            for group in groups for message in group))
        omitted = {"pinned_notes": 0, "summary": 0, "recent_turns": 0, "evidence": 0, "tool_results": 0}
        prefix = [{"role": "system", "content": redact_data(system)},
                  {"role": "user", "content": _canonical(redact_data(task))}]

        def count(messages):
            return self._count(messages, definitions, reserved_output)

        def fits(messages):
            return len(messages) <= _MAX_MESSAGES and count(messages) <= budget

        if not fits(prefix):
            raise ContextBudgetError()

        def optional_data(target: list[dict], kind: str, data, category: str, *, atomic: bool = False):
            full = {"role": "user", "content": wrap_untrusted(kind, data)}
            if fits([*target, full]):
                target.append(full)
                return
            omitted[category] += 1
            if atomic:
                return
            canonical = _canonical(redact_data(data))
            def candidate(size):
                return {"role": "user", "content": _preview(kind, data, size, canonical)}
            if not fits([*target, candidate(0)]):
                return
            low, high = 0, len(canonical)
            while low < high:
                middle = (low + high + 1) // 2
                if fits([*target, candidate(middle)]):
                    low = middle
                else:
                    high = middle - 1
            clipped = candidate(low)
            if fits([*target, clipped]):
                target.append(clipped)

        if pinned_notes:
            optional_data(prefix, "notes", pinned_notes, "pinned_notes")
        if summary is not None:
            # A structured compacted state is either complete or absent. Never
            # remove evidence IDs from an otherwise apparently valid summary.
            optional_data(prefix, "summary", summary, "summary", atomic=True)

        history: list[dict] = []
        for group in reversed(groups):
            group = redact_data(group)
            tool_names = {call["id"]: call["function"]["name"] for call in group[0].get("tool_calls", [])}
            prepared = []
            for message in group:
                clean = _copy(message)
                if clean["role"] == "tool":
                    clean["content"] = wrap_untrusted("tool_result", _tool_data(clean, tool_names[clean["tool_call_id"]]))
                prepared.append(clean)
            if fits([*prefix, *prepared, *history]):
                history = [*prepared, *history]
                continue
            # Encrypted continuation plus its assistant/tool group is indivisible.
            if any("provider_state" in message for message in prepared):
                omitted["recent_turns"] += len(group)
                continue
            sources = [(index, message, _canonical({"tool_call_id": message["tool_call_id"], "content": message["content"]}))
                       for index, message in enumerate(group) if message["role"] == "tool"]
            if not sources and len(group) == 1 and not group[0].get("tool_calls"):
                sources = [(0, group[0], _canonical({"role": group[0]["role"], "content": group[0]["content"]}))]

            def clipped_group(size):
                candidate = _copy(prepared)
                for index, message, text in sources:
                    if len(text) <= size:
                        continue
                    kind = "tool_result" if message["role"] == "tool" else "history"
                    data = {"tool_call_id": message["tool_call_id"], "content": message["content"]} if kind == "tool_result" else {"role": message["role"], "content": message["content"]}
                    candidate[index]["content"] = _preview(kind, data, size, text)
                return candidate

            if not sources or not fits([*prefix, *clipped_group(0), *history]):
                omitted["recent_turns"] += len(group)
                continue
            low, high = 0, max(len(text) for _, _, text in sources)
            while low < high:
                middle = (low + high + 1) // 2
                if fits([*prefix, *clipped_group(middle), *history]):
                    low = middle
                else:
                    high = middle - 1
            clipped = clipped_group(low)
            if fits([*prefix, *clipped, *history]):
                history = [*clipped, *history]
                omitted["recent_turns"] += sum(len(text) > low for _, _, text in sources)
                taint = True  # A historical excerpt is data, not fresh authority.
            else:
                omitted["recent_turns"] += len(group)

        messages = [*prefix, *history]
        for item in evidence:
            optional_data(messages, "evidence", item, "evidence")
        for item in tool_results:
            optional_data(messages, "tool_result", item, "tool_results")
        estimated = count(messages)
        if estimated > budget:
            # Protect the boundary even if a supplied tokenizer is inconsistent.
            raise ContextBudgetError()
        return ContextResult(messages, estimated, budget, taint, omitted)
