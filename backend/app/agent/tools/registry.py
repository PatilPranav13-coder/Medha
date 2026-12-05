"""Bounded JSON tools with owner grants, exact approvals and fenced dispatch.

Handlers are reviewed application code, never model-supplied Python. Execution
tools delegate to the isolated worker; this registry provides no host executor.
External MCP adapters may register reviewed ToolSpecs through this same seam.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import timezone
import hashlib
import inspect
import json
import math
from typing import Any, Awaitable, Callable, Iterable

import jsonschema
from sqlalchemy import select

from app.agent.models import AgentRun, AgentStep
from app.agent.queue import Claim, LostLease, fenced_run
from app.agent.runtime import PreparedAction, ToolError, ToolRuntime
from app.agent.service import canonical, clean, content_hash, owned_run
from app.agent.tools.models import AgentToolAudit
from app.agent.tools.policy import (
    NAME_PATTERN, PERMISSION_PATTERN, RISKS, action_binding, approval_hash,
    approval_required, owner_policy, permitted, policy_hash,
)
from app.core.config import settings
from app.models import utc_now

MAX_ARGUMENT_BYTES = 1_048_576
MAX_RESULT_BYTES = 1_048_576
MAX_SCHEMA_BYTES = 65_536
MAX_JSON_DEPTH = 32
MAX_JSON_NODES = 32_768
AUDIT_OUTCOMES = frozenset({
    "prepare_error", "approval_required", "authorized", "completed", "error", "dispatch", "result",
    "execution_refused", "unknown_tool", "invalid_arguments", "permission_denied", "invalid_result",
    "tool_timeout", "tool_unavailable", "tool_failed",
})


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arguments_schema: dict
    result_schema: dict
    risk: str
    permission: str
    timeout_seconds: float
    idempotent: bool
    version: str
    handler: Callable[[AgentRun, dict, str], Awaitable[dict]]
    normalize_arguments: Callable[[dict], dict] | None = None
    available: Callable[[], bool] | None = None


def _bounded_json(value: Any, maximum: int, *, object_required=True):
    if object_required and not isinstance(value, dict):
        raise ValueError("invalid_json")
    remaining = MAX_JSON_NODES

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        if depth > MAX_JSON_DEPTH or remaining < 0:
            raise ValueError("invalid_json")
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str) or "\x00" in key:
                    raise ValueError("invalid_json")
                visit(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                visit(child, depth + 1)
        elif isinstance(item, str):
            if "\x00" in item:
                raise ValueError("invalid_json")
        elif item is not None and type(item) not in (bool, int, float):
            raise ValueError("invalid_json")

    visit(value, 0)
    try:
        encoded = canonical(value).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ValueError("invalid_json") from None
    if len(encoded) > maximum:
        raise ValueError("invalid_json")
    return json.loads(encoded)


def _checked_schema(raw: dict) -> dict:
    """Resolve only finite, local pointers before a validator can see a schema."""
    schema = _bounded_json(raw, MAX_SCHEMA_BYTES)
    references: list[str] = []

    def inspect_schema(item):
        if isinstance(item, dict):
            if any(key in item for key in ("$id", "$dynamicRef", "$recursiveRef")):
                raise ValueError("invalid_tool_schema")
            if "$ref" in item:
                ref = item["$ref"]
                if not isinstance(ref, str) or not ref.startswith(("#/$defs/", "#/definitions/")):
                    raise ValueError("invalid_tool_schema")
                references.append(ref)
            for child in item.values():
                inspect_schema(child)
        elif isinstance(item, list):
            for child in item:
                inspect_schema(child)

    def resolve(ref):
        current = schema
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, dict) or token not in current:
                raise ValueError("invalid_tool_schema")
            current = current[token]
        if not isinstance(current, (dict, bool)):
            raise ValueError("invalid_tool_schema")
        return current

    checked_refs = set()

    def reject_cycles(item, active):
        if isinstance(item, dict):
            if "$ref" in item:
                ref = item["$ref"]
                if ref in active:
                    raise ValueError("invalid_tool_schema")
                if ref not in checked_refs:
                    reject_cycles(resolve(ref), active | {ref})
                    checked_refs.add(ref)
            for key, child in item.items():
                if key != "$ref":
                    reject_cycles(child, active)
        elif isinstance(item, list):
            for child in item:
                reject_cycles(child, active)

    try:
        inspect_schema(schema)
        for ref in references:
            resolve(ref)
        reject_cycles(schema, frozenset())
        jsonschema.Draft202012Validator.check_schema(schema)
    except (ValueError, TypeError, KeyError, RecursionError, jsonschema.SchemaError):
        raise ValueError("invalid_tool_schema") from None
    return schema


class ToolRegistry:
    def __init__(self, specs: Iterable[ToolSpec] = ()):
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if len(self._specs) >= 128:
                raise ValueError("too_many_tools")
            if not isinstance(spec, ToolSpec) or not isinstance(spec.name, str) or NAME_PATTERN.fullmatch(spec.name) is None:
                raise ValueError("invalid_tool_spec")
            if spec.name in self._specs:
                raise ValueError("duplicate_tool")
            if (not isinstance(spec.description, str) or not 1 <= len(spec.description) <= 4000
                    or "\x00" in spec.description or not isinstance(spec.risk, str) or spec.risk not in RISKS
                    or not isinstance(spec.permission, str) or PERMISSION_PATTERN.fullmatch(spec.permission) is None
                    or type(spec.idempotent) is not bool or type(spec.timeout_seconds) not in (int, float)
                    or not math.isfinite(spec.timeout_seconds) or not 0 < spec.timeout_seconds <= 300
                    or not isinstance(spec.version, str) or not 1 <= len(spec.version) <= 64
                    or any(ord(char) < 32 for char in spec.version)
                    or not inspect.iscoroutinefunction(spec.handler)
                    or spec.normalize_arguments is not None and not callable(spec.normalize_arguments)
                    or spec.available is not None and not callable(spec.available)):
                raise ValueError("invalid_tool_spec")
            try:
                spec.description.encode("utf-8")
                spec.version.encode("utf-8")
            except UnicodeError:
                raise ValueError("invalid_tool_spec") from None
            self._specs[spec.name] = replace(spec, arguments_schema=_checked_schema(spec.arguments_schema),
                                              result_schema=_checked_schema(spec.result_schema))

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name) if isinstance(name, str) else None

    def __iter__(self):
        return iter(self._specs.values())

    def __len__(self):
        return len(self._specs)


def _available(spec) -> bool:
    if spec.available is None:
        return True
    try:
        return spec.available() is True
    except Exception:
        return False


def _arguments(db, spec, raw):
    try:
        args = _bounded_json(raw, MAX_ARGUMENT_BYTES)
        if clean(db, args) != args:
            raise ValueError("credential_content_rejected")
        jsonschema.Draft202012Validator(spec.arguments_schema).validate(args)
        if spec.normalize_arguments is not None:
            args = _bounded_json(spec.normalize_arguments(args), MAX_ARGUMENT_BYTES)
            if clean(db, args) != args:
                raise ValueError("credential_content_rejected")
            jsonschema.Draft202012Validator(spec.arguments_schema).validate(args)
        return args
    except Exception:
        raise ToolError("invalid_arguments") from None


class RegistryRuntime(ToolRuntime):
    def __init__(self, registry: ToolRegistry, session_factory, cancel_callback=None):
        self.registry = registry
        self.session_factory = session_factory
        self.cancel_callback = cancel_callback

    def catalog(self, user_id: str) -> list[dict]:
        if not settings.agent_enabled:
            return []
        with self.session_factory() as db:
            policy = owner_policy(db, user_id)
            return [{"name": spec.name, "description": spec.description, "risk": spec.risk,
                     "permission": spec.permission, "timeout_seconds": spec.timeout_seconds,
                     "idempotent": spec.idempotent, "version": spec.version,
                     "arguments_schema": _bounded_json(spec.arguments_schema, MAX_SCHEMA_BYTES),
                     "result_schema": _bounded_json(spec.result_schema, MAX_SCHEMA_BYTES),
                     "available": permitted(spec, policy) and _available(spec)}
                    for spec in self.registry]

    def definitions(self, run) -> list[dict]:
        if not settings.agent_enabled:
            return []
        with self.session_factory() as db:
            try:
                current = owned_run(db, run.user_id, run.id)
                policy = owner_policy(db, current.user_id)
                return [{"type": "function", "function": {"name": spec.name,
                         "description": spec.description,
                         "parameters": _bounded_json(spec.arguments_schema, MAX_SCHEMA_BYTES)}}
                        for spec in self.registry if permitted(spec, policy, current) and _available(spec)]
            except (ValueError, AttributeError, ToolError):
                return []

    def _prepare(self, db, run, call):
        if not settings.agent_enabled:
            raise ToolError("tool_unavailable")
        if not isinstance(call, dict):
            raise ToolError("invalid_arguments")
        spec = self.registry.get(call.get("name"))
        if spec is None:
            raise ToolError("unknown_tool")
        policy = owner_policy(db, run.user_id)
        if not permitted(spec, policy, run):
            raise ToolError("permission_denied")
        if not _available(spec):
            raise ToolError("tool_unavailable")
        args = _arguments(db, spec, call.get("arguments"))
        return PreparedAction(spec.name, args, risk=spec.risk, idempotent=spec.idempotent,
                              policy_hash=policy_hash(spec, policy, run))

    def prepare(self, run, call):
        with self.session_factory() as db:
            try:
                current = owned_run(db, run.user_id, run.id)
            except (AttributeError, ValueError):
                raise ToolError("permission_denied") from None
            return self._prepare(db, current, call)

    def audit(self, db, run, action_id, name, arguments, outcome, approved_by=None):
        """Append to the caller transaction; never persist arguments or exceptions."""
        try:
            current = owned_run(db, run.user_id, run.id)
        except (AttributeError, ValueError):
            raise ToolError("permission_denied") from None
        step = db.scalar(select(AgentStep).where(AgentStep.id == action_id, AgentStep.run_id == current.id))
        safe_name = name if self.registry.get(name) is not None else "unknown_tool"
        try:
            argument_hash = content_hash(_bounded_json(arguments, MAX_ARGUMENT_BYTES, object_required=False))
        except (ValueError, TypeError, RecursionError):
            argument_hash = hashlib.sha256(b"invalid-or-oversized-tool-arguments").hexdigest()
        action = step.data.get("action") if step is not None and isinstance(step.data, dict) else None
        pending = current.pending_approval
        if not isinstance(action, dict) and isinstance(pending, dict) and pending.get("step_id") == action_id:
            action = pending.get("action")
        action_digest = argument_hash
        policy_digest = None
        if isinstance(action, dict) and action.get("name") == safe_name:
            try:
                action_digest = content_hash(_bounded_json(action, MAX_ARGUMENT_BYTES + 4096))
                candidate = action.get("policy_hash")
                if isinstance(candidate, str) and len(candidate) == 64 and all(c in "0123456789abcdef" for c in candidate):
                    policy_digest = candidate
            except (ValueError, TypeError):
                pass
        db.add(AgentToolAudit(user_id=current.user_id, run_id=current.id,
            step_id=step.id if step is not None else None, tool_name=safe_name,
            argument_hash=argument_hash, action_hash=action_digest, policy_hash=policy_digest,
            outcome=outcome if isinstance(outcome, str) and outcome in AUDIT_OUTCOMES else "error",
            approved_by=approved_by if approved_by == current.user_id else None))

    def _authorized_execution(self, db, caller, action, action_id):
        try:
            current = owned_run(db, caller.user_id, caller.id)
        except (AttributeError, ValueError):
            raise ToolError("permission_denied") from None
        expiry = current.lease_expires_at
        if expiry is not None and expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        if (current.state != "running" or not current.lease_token
                or current.lease_token != caller.lease_token or expiry is None or expiry <= utc_now()):
            raise ToolError("permission_denied")
        try:
            current = fenced_run(db, Claim(current.id, caller.lease_token))
        except LostLease:
            raise ToolError("permission_denied") from None
        step = db.scalar(select(AgentStep).where(AgentStep.id == action_id, AgentStep.run_id == current.id))
        if (not isinstance(action, PreparedAction) or step is None or step.type != "tool_call"
                or step.status != "started" or current.checkpoint.get("active_step_id") != action_id
                or not isinstance(step.data, dict) or step.data.get("execution_started") is not True):
            raise ToolError("permission_denied")
        fresh = self._prepare(db, current, {"name": action.name, "arguments": action.arguments})
        if fresh != action or step.data.get("action") != action_binding(fresh):
            raise ToolError("permission_denied")
        if approval_required(current, fresh) and current.checkpoint.get("approved_action_hash") != approval_hash(current, fresh, action_id):
            raise ToolError("permission_denied")
        return current, self.registry.get(fresh.name)

    def _record_refusal(self, run, action, action_id, outcome):
        try:
            with self.session_factory() as db:
                self.audit(db, run, action_id, getattr(action, "name", None),
                           getattr(action, "arguments", None), outcome)
                db.commit()
        except Exception:
            # A forged owner/run cannot create an audit record in another owner scope.
            return

    async def execute(self, run, action, action_id):
        try:
            with self.session_factory() as db:
                current, spec = self._authorized_execution(db, run, action, action_id)
                approved = current.user_id if approval_required(current, action) else None
                self.audit(db, current, action_id, action.name, action.arguments, "dispatch", approved_by=approved)
                db.commit()
                db.refresh(current)
                db.expunge(current)
        except ToolError:
            self._record_refusal(run, action, action_id, "execution_refused")
            raise
        try:
            result = await asyncio.wait_for(spec.handler(current, action.arguments, action_id), spec.timeout_seconds)
        except asyncio.TimeoutError:
            self._record_refusal(run, action, action_id, "tool_timeout")
            raise ToolError("tool_timeout") from None
        except ToolError:
            self._record_refusal(run, action, action_id, "error")
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            self._record_refusal(run, action, action_id, "tool_failed")
            raise ToolError("tool_failed") from None
        try:
            result = _bounded_json(result, MAX_RESULT_BYTES)
            with self.session_factory() as db:
                result = _bounded_json(clean(db, result), MAX_RESULT_BYTES)
                jsonschema.Draft202012Validator(spec.result_schema).validate(result)
                self.audit(db, current, action_id, action.name, action.arguments, "result")
                db.commit()
            return result
        except Exception:
            self._record_refusal(run, action, action_id, "invalid_result")
            raise ToolError("invalid_result") from None

    async def cancel(self, run_id):
        if self.cancel_callback is not None:
            await self.cancel_callback(run_id)

    async def cancel_claim(self, run_id, claim_token):
        if self.cancel_callback is not None:
            await self.cancel_callback(run_id, claim_token)
