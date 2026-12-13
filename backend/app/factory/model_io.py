"""One bounded owner-authorized model invocation and its measured usage."""
from __future__ import annotations

import ipaddress
import json
import os
import time
from urllib.parse import urlsplit

from app.core.config import settings
from app.db import SessionLocal
from app.gateway.models import ModelProfile, UsageEntry
from app.gateway.profiles import TIERS, allowance_for, profiles_for
from app.gateway.service import Gateway, TASK_TIERS, estimate_input_tokens
from app.gateway.types import GatewayRequest


class ModelFailure(ValueError):
    def __init__(self, message: str, usage: dict | None = None, code: str = "factory_model_invalid_output"):
        super().__init__(message)
        self.code = code
        self.usage = usage or {"tokens": 0}


def auto_profile(profile: ModelProfile) -> bool:
    selected = {name.strip() for name in os.getenv("MEDHA_FACTORY_AUTO_PROFILES", "").split(",") if name.strip()}
    if selected:
        return profile.id in selected
    if profile.provider == "medha_native":
        return True
    if profile.provider != "openai_compat" or profile.input_price_per_million or profile.output_price_per_million:
        return False
    host = urlsplit(profile.base_url).hostname or ""
    try:
        return ipaddress.ip_address(host).is_loopback or ipaddress.ip_address(host).is_private
    except ValueError:
        return host in {"localhost", "ollama", "vllm"}


def planning_limit(token_budget: int) -> int:
    """The scheduler grants at most one quarter of a run to each planning attempt."""
    return max(1, token_budget // 4)


def call_limits(
    profile: ModelProfile, estimated: int, schema_size: int, remaining: int,
) -> tuple[int, int, bool]:
    """Profile-specific request size and output ceiling shared by preview and execution."""
    schema_ids = {name.strip() for name in os.getenv("MEDHA_FACTORY_SCHEMA_PROFILES", "").split(",")}
    use_schema = profile.provider == "openai_compat" and profile.id in schema_ids
    size = schema_size if use_schema else estimated
    output = min(8192, remaining - size, profile.max_output_tokens, profile.context_window - size - 256)
    return size, output, use_schema


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def decode_object(text: str) -> dict:
    text = text.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
        text = text.split("\n", 1)[1][:-4]
    data = json.loads(text, object_pairs_hook=_unique_keys)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


async def complete_json(payload: dict, messages: list[dict], task_type: str) -> tuple[dict, dict]:
    if not settings.agent_enabled:
        raise ModelFailure("Enable MEDHA_AGENT_ENABLED and configure an authorized model profile.", code="factory_model_disabled")
    total = payload["token_budget"]
    remaining = min(total, payload.get("remaining_tokens", total), payload.get("max_call_tokens", total))
    estimated = estimate_input_tokens(GatewayRequest(messages))
    if remaining <= estimated:
        raise ModelFailure("The assigned token budget is too small for the task context.", code="factory_model_budget")
    started = time.monotonic()
    with SessionLocal() as db:
        profiles = profiles_for(db, payload["user_id"])
        allowance = allowance_for(db, payload["user_id"])
        preferred = payload.get("model") or allowance.preferred_profile_id
        if preferred:
            profiles = [p for p in profiles if p.id == preferred]
        else:
            ceiling = TIERS[TASK_TIERS[task_type]]
            profiles = [p for p in profiles if auto_profile(p) and TIERS[p.tier] <= ceiling]
        profiles.sort(key=lambda p: (-TIERS[p.tier], -p.max_output_tokens, p.id))
        plan_schema = payload.get("response_schema")
        schema_size = estimate_input_tokens(GatewayRequest(messages, response_schema=plan_schema)) if plan_schema else estimated
        budget_limited = False
        for profile in profiles:
            input_size, output, use_schema = call_limits(profile, estimated, schema_size, remaining)
            if profile.context_window <= input_size + 256 or profile.max_output_tokens < 1:
                continue
            if remaining <= input_size:
                budget_limited = True
                continue
            schema = plan_schema if use_schema else None
            break
        else:
            if budget_limited:
                raise ModelFailure("The task context and response schema exceed the available model budget.",
                                   code="factory_model_budget")
            raise ModelFailure("Select an enabled model profile with an adequate context window and owner allowance.",
                               code="factory_model_profile_unavailable")
        timeout = settings.factory_model_timeout_seconds
        request = GatewayRequest(messages, max_output_tokens=output, response_schema=schema,
                                 timeout_seconds=timeout if timeout != 180 else None)
        result = await Gateway(db).complete(payload["user_id"], payload["run_id"], request,
            task_type=task_type, profile_id=profile.id, run_token_limit=total, run_cost_limit=allowance.daily_cost_usd,
            allow_fallback=False)
        charges = []
        for event in result["usage"]:
            row = db.get(UsageEntry, event["call_id"])
            if not row or row.user_id != payload["user_id"] or row.run_id != payload["run_id"]:
                # A provider was contacted. The scheduler charges unknown usage conservatively.
                raise RuntimeError("Could not reconcile the model usage ledger.")
            reported = (row.input_tokens or 0) + (row.output_tokens or 0)
            charged = reported if row.accounting_quality == "reported" else max(reported, row.reserved_tokens)
            charges.append({"tokens": charged, "input_tokens": row.input_tokens, "output_tokens": row.output_tokens,
                            "quality": row.accounting_quality, "profile_id": row.profile_id, "call_id": row.id})
        usage = {"tokens": sum(item["tokens"] for item in charges), "calls": charges, "profile_id": profile.id,
                 "latency_ms": round((time.monotonic() - started) * 1000)}
    if result.get("error"):
        code = result["error"].get("code", "provider_error")
        raise ModelFailure(f"Model gateway stopped the request ({code}). Check profile availability and budgets.", usage,
                           "factory_model_budget" if code == "budget_exhausted" else "factory_model_provider_unavailable")
    if result["tool_calls"] or result["stop_reason"] in {"length", "max_tokens", "incomplete", "content_filter"}:
        raise ModelFailure("The model did not finish the requested JSON. Check its output limit.", usage)
    try:
        return decode_object(result["text"]), usage
    except (ValueError, RecursionError) as exc:
        raise ModelFailure("The model returned invalid structured JSON.", usage) from exc
