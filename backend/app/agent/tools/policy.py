"""Fail-closed grants and one canonical exact-action approval binding.

The default grant contains fixed local reads and deterministic calculations.
An operator-managed row replaces that default, including an explicit deny-all
row. Run owners can only reduce their grants through a run allowlist.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from sqlalchemy import update

from app.agent.runtime import PreparedAction, ToolError
from app.agent.service import clean, content_hash
from app.agent.tools.models import AgentToolAllowance
from app.models import User, utc_now

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
PERMISSION_PATTERN = re.compile(r"[a-z][a-z0-9_.:-]{0,63}\Z")
SAFE_TOOL_NAMES = frozenset({"context_fetch", "project_search", "evidence_search", "memory_read",
                           "csv_summary", "linear_regression", "brayton_sweep", "decay_ode"})
SAFE_PERMISSIONS = frozenset({"context:read", "project:read", "memory:read", "compute:run"})
RISKS = frozenset({"read", "write", "execute", "network"})


@dataclass(frozen=True)
class OwnerToolPolicy:
    user_id: str
    tool_names: frozenset[str]
    permissions: frozenset[str]
    revision: int


def _names(values, pattern, maximum=256) -> frozenset[str]:
    if not isinstance(values, (list, tuple, set, frozenset)) or len(values) > maximum:
        raise ValueError("invalid_tool_allowance")
    if any(not isinstance(value, str) or pattern.fullmatch(value) is None for value in values):
        raise ValueError("invalid_tool_allowance")
    return frozenset(values)


def owner_policy(db, user_id: str) -> OwnerToolPolicy:
    if not isinstance(user_id, str) or db.get(User, user_id) is None:
        raise ToolError("permission_denied")
    row = db.get(AgentToolAllowance, user_id, populate_existing=True)
    if row is None:
        return OwnerToolPolicy(user_id, SAFE_TOOL_NAMES, SAFE_PERMISSIONS, 0)
    try:
        names = _names(row.tool_names, NAME_PATTERN)
        permissions = _names(row.permissions, PERMISSION_PATTERN)
        if type(row.revision) is not int or not 1 <= row.revision <= 2_147_483_647:
            raise ValueError("invalid_tool_allowance")
    except (ValueError, TypeError):
        raise ToolError("permission_denied") from None
    return OwnerToolPolicy(user_id, names, permissions, row.revision)


def configure_allowance(db, user_id: str, tool_names, permissions) -> AgentToolAllowance:
    """Operator-only primitive. The caller owns this transaction; no HTTP grants."""
    names = _names(tool_names, NAME_PATTERN)
    grants = _names(permissions, PERMISSION_PATTERN)
    metadata = {"tool_names": sorted(names), "permissions": sorted(grants)}
    if clean(db, metadata) != metadata:
        raise ValueError("credential_content_rejected")
    # Serialize initial inserts as well as updates on both PostgreSQL and SQLite.
    locked = db.execute(update(User).where(User.id == user_id).values(id=User.id),
                        execution_options={"synchronize_session": False})
    if locked.rowcount != 1:
        raise ValueError("unknown_user")
    row = db.get(AgentToolAllowance, user_id, populate_existing=True)
    if row is None:
        row = AgentToolAllowance(user_id=user_id, revision=1)
        db.add(row)
    else:
        if type(row.revision) is not int or not 1 <= row.revision < 2_147_483_647:
            raise ValueError("invalid_tool_allowance")
        row.revision += 1
    row.tool_names = sorted(names)
    row.permissions = sorted(grants)
    row.updated_at = utc_now()
    db.flush()
    return row


def run_grants(run) -> tuple[frozenset[str], frozenset[str]]:
    try:
        flags = run.flags
        if not isinstance(flags, dict) or type(flags.get("tainted", False)) is not bool:
            raise ValueError("invalid_tool_allowance")
        names = _names(flags.get("tool_allowlist", []), NAME_PATTERN, 64)
        preapproved = _names(flags.get("preapproved_tools", []), NAME_PATTERN, 64)
        if not preapproved <= names:
            raise ValueError("invalid_tool_allowance")
        return names, preapproved
    except (ValueError, TypeError):
        raise ToolError("permission_denied") from None


def permitted(spec, policy: OwnerToolPolicy, run=None) -> bool:
    allowed = spec.name in policy.tool_names and spec.permission in policy.permissions
    return allowed and (run is None or spec.name in run_grants(run)[0])


def policy_hash(spec, policy: OwnerToolPolicy, run) -> str:
    names, preapproved = run_grants(run)
    return content_hash({
        "user_id": policy.user_id, "run_id": run.id, "revision": policy.revision,
        "owner_tools": sorted(policy.tool_names), "owner_permissions": sorted(policy.permissions),
        "run_tools": sorted(names), "preapproved_tools": sorted(preapproved),
        "tainted": run.flags.get("tainted", False),
        "tool": {"name": spec.name, "version": spec.version, "risk": spec.risk,
                 "permission": spec.permission, "idempotent": spec.idempotent,
                 "timeout_seconds": spec.timeout_seconds,
                 "arguments_schema": spec.arguments_schema, "result_schema": spec.result_schema},
    })


def action_binding(action: PreparedAction) -> dict:
    binding = {"name": action.name, "arguments": action.arguments,
               "risk": action.risk, "idempotent": action.idempotent}
    if action.policy_hash is not None:
        binding["policy_hash"] = action.policy_hash
    return binding


def approval_binding(run, action: PreparedAction, action_id: str) -> dict:
    return {"run_id": run.id, "step_id": action_id, "kind": "tool", "action": action_binding(action),
            "tainted": bool(run.flags.get("tainted")),
            "criteria_hash": content_hash(run.acceptance_criteria)}


def approval_hash(run, action: PreparedAction, action_id: str) -> str:
    return content_hash(approval_binding(run, action, action_id))


def approval_required(run, action: PreparedAction) -> bool:
    _, preapproved = run_grants(run)
    return bool(action.requires_approval
                or action.risk in {"write", "execute", "network"} and run.flags.get("tainted", False)
                or action.risk in {"execute", "network"} and action.name not in preapproved)
