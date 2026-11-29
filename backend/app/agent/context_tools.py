"""Run-private fetch for content omitted from a bounded model prompt."""
from __future__ import annotations

import jsonschema

from app.agent.context_store import get_content
from app.agent.runtime import PreparedAction, ToolError, ToolRuntime

FETCH_SCHEMA = {"type": "object", "properties": {
    "sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
    "offset": {"type": "integer", "minimum": 0, "maximum": 1_048_576},
    "length": {"type": "integer", "minimum": 1, "maximum": 8192}},
    "required": ["sha256"], "additionalProperties": False}


class ContextRuntime(ToolRuntime):
    def __init__(self, session_factory, delegate):
        self.session_factory = session_factory
        self.delegate = delegate

    def definitions(self, run):
        definitions = self.delegate.definitions(run)
        if "context_fetch" in run.flags.get("tool_allowlist", []):
            definitions = [*definitions, {"type": "function", "function": {
                "name": "context_fetch", "description": "Fetch a bounded range of this run's stored output by its content hash.",
                "parameters": FETCH_SCHEMA}}]
        return definitions

    def prepare(self, run, call):
        if call.get("name") != "context_fetch":
            return self.delegate.prepare(run, call)
        try:
            jsonschema.Draft202012Validator(FETCH_SCHEMA).validate(call.get("arguments"))
        except jsonschema.ValidationError:
            raise ToolError("invalid_arguments") from None
        return PreparedAction("context_fetch", call["arguments"], "read", True)

    async def execute(self, run, action, action_id):
        if action.name != "context_fetch":
            return await self.delegate.execute(run, action, action_id)
        arguments = action.arguments
        try:
            with self.session_factory() as db:
                return get_content(db, run.user_id, run.id, arguments["sha256"],
                                   offset=arguments.get("offset", 0), length=arguments.get("length", 8192))
        except ValueError:
            raise ToolError("invalid_arguments") from None

    async def cancel(self, run_id):
        await self.delegate.cancel(run_id)

    async def cancel_claim(self, run_id, claim_token):
        await self.delegate.cancel_claim(run_id, claim_token)
