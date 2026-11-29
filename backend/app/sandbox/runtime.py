"""Sandbox tool seam, replaced/extended by the general registry in WP5."""
from __future__ import annotations

import jsonschema

from app.agent.runtime import PreparedAction, ToolError, ToolRuntime
from app.core.config import settings
from app.db import SessionLocal
from app.sandbox.client import SandboxClient
from app.sandbox.jobs import validate_specification

STRING = {"type": "string"}
FILES = {"type": "object", "maxProperties": 128, "additionalProperties": {"type": "string", "maxLength": 1_048_576}}
COMMAND = {"type": "array", "minItems": 1, "maxItems": 32, "items": {"type": "string", "maxLength": 1000}}


def _schema(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


SANDBOX_TOOLS = {
    "workspace_read": ("Read a bounded text range in this run's private workspace.", "read",
        _schema({"path": STRING, "offset": {"type": "integer", "minimum": 0, "maximum": 1_000_000},
                 "length": {"type": "integer", "minimum": 1, "maximum": 16_384}}, ["path"])),
    "workspace_write": ("Write a text file in this run's quota-limited workspace.", "write",
        _schema({"path": STRING, "content": {"type": "string", "maxLength": 128_000}}, ["path", "content"])),
    "workspace_list": ("List paths and content hashes in this run's workspace.", "read", _schema({}, [])),
    "run_python": ("Run Python files in an offline restricted container; no package installation.", "execute",
        _schema({"files": FILES, "command": COMMAND, "limits": {"type": "object"}}, ["command"])),
    "run_node": ("Run Node files in an offline restricted container; no package installation.", "execute",
        _schema({"files": FILES, "command": COMMAND, "limits": {"type": "object"}}, ["command"])),
    "run_tests": ("Run unittest or Node's built-in test runner in the isolated workspace.", "execute",
        _schema({"language": {"enum": ["python", "node"]}, "files": FILES,
                 "command": COMMAND, "limits": {"type": "object"}, "review": {"type": "boolean"}}, ["language", "command"])),
}


def sandbox_spec(name: str, arguments: dict) -> tuple[str, dict]:
    if name.startswith("workspace_"):
        return name, arguments
    language = "python" if name == "run_python" else "node" if name == "run_node" else arguments["language"]
    command = arguments["command"]
    if name == "run_tests" and (language == "python" and command[:3] != ["python", "-m", "unittest"]
                                or language == "node" and command[:2] != ["node", "--test"]):
        raise ValueError("invalid_test_command")
    spec = {"language": language, "command": command, "files": arguments.get("files", {}),
            "limits": arguments.get("limits", {})}
    if name == "run_tests":
        if type(arguments.get("review", False)) is not bool:
            raise ValueError("invalid_check_mode")
        spec["check_mode"] = "review" if arguments.get("review", False) else "tests"
    return "execute", spec


class SandboxRuntime(ToolRuntime):
    def __init__(self, session_factory=SessionLocal, client=None):
        self.client = client or SandboxClient(session_factory)

    def definitions(self, run):
        if not settings.sandbox_enabled:
            return []
        return [{"type": "function", "function": {"name": name, "description": value[0], "parameters": value[2]}}
                for name, value in SANDBOX_TOOLS.items() if name in run.flags.get("tool_allowlist", [])]

    def prepare(self, run, call):
        name = call.get("name")
        if name not in SANDBOX_TOOLS:
            raise ToolError("unknown_tool")
        if not settings.sandbox_enabled:
            raise ToolError("tool_unavailable")
        description, risk, schema = SANDBOX_TOOLS[name]
        arguments = call.get("arguments")
        try:
            jsonschema.Draft202012Validator(schema).validate(arguments)
            operation, spec = sandbox_spec(name, arguments)
            validate_specification(operation, spec)
        except (ValueError, TypeError, KeyError, jsonschema.ValidationError):
            raise ToolError("invalid_arguments") from None
        return PreparedAction(name, arguments, risk=risk, idempotent=True)

    async def execute(self, run, action, action_id):
        operation, specification = sandbox_spec(action.name, action.arguments)
        return await self.client.execute(run, action_id, operation, specification)

    async def cancel(self, run_id):
        await self.client.cancel(run_id)

    async def cancel_claim(self, run_id, claim_token):
        await self.client.cancel(run_id, claim_token)
