"""Tool runtime contract; production uses the validated registry."""
from __future__ import annotations

from dataclasses import dataclass


class ToolError(Exception):
    def __init__(self, code: str):
        self.code = code if code in {"unknown_tool", "invalid_arguments", "permission_denied", "invalid_result",
                                    "tool_timeout", "tool_unavailable", "tool_failed"} else "tool_failed"
        super().__init__(self.code)


@dataclass(frozen=True)
class PreparedAction:
    name: str
    arguments: dict
    risk: str = "read"
    idempotent: bool = True
    requires_approval: bool = False
    policy_hash: str | None = None


class ToolRuntime:
    def definitions(self, run) -> list[dict]:
        return []

    def prepare(self, run, call: dict) -> PreparedAction:
        raise ToolError("unknown_tool")

    async def execute(self, run, action: PreparedAction, action_id: str) -> dict:
        raise ToolError("unknown_tool")

    def audit(self, db, run, action_id: str, name: str, arguments,
              outcome: str, approved_by: str | None = None) -> None:
        """Append metadata in the caller's transaction; injected test seams may omit it."""
        return None

    async def cancel(self, run_id: str) -> None:
        return None

    async def cancel_claim(self, run_id: str, claim_token: str) -> None:
        await self.cancel(run_id)
