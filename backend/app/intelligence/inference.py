"""Server-controlled model calls. Generated text cannot grant authority."""
from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.factory.model_io import decode_object
from app.gateway.service import Gateway, estimate_input_tokens
from app.gateway.types import GatewayRequest
from app.intelligence.planning import classification_request, output_limit
from app.intelligence.routing import select_profile
from app.intelligence.understanding import Task, classify
from app.services.ai import AIProviderError
from app.services.model_context import PromptBudget


async def refine(db: Session, owner: str, task_id: str, profile_id: str, prompt: str, task: Task) -> Task:
    # No retrieved data, deployment settings or tool definitions are available to this call.
    request = classification_request(prompt, task)
    select_profile(db, owner, "planning", estimate_input_tokens(request), request.max_output_tokens,
                   profile_id=profile_id, require_schema=True, run_id=task_id)
    result = await Gateway(db).complete(owner, task_id, request, task_type="planning",
                                        profile_id=profile_id, allow_fallback=False)
    if result.get("error") or result["tool_calls"] or result["stop_reason"] not in {"stop", "end_turn"}:
        raise ValueError("classification_failed")
    return classify(prompt, decode_object(result["text"]))


@dataclass
class RoutedTurn:
    owner: str
    task_id: str
    name: str
    task_type: str
    budget: PromptBudget
    provider: str = "gateway"

    async def generate(self, messages: list[dict[str, str]], on_usage: Callable) -> AsyncGenerator[str, None]:
        request = GatewayRequest(messages, max_output_tokens=output_limit())
        with SessionLocal() as db:
            # Recalculate against the real fitted context, then let Gateway reserve it atomically.
            select_profile(db, self.owner, self.task_type, estimate_input_tokens(request),
                           request.max_output_tokens, profile_id=self.name, run_id=self.task_id)
            result = await Gateway(db).complete(self.owner, self.task_id, request, task_type=self.task_type,
                                                profile_id=self.name, allow_fallback=False)
            if result.get("error") or result["tool_calls"] or result["stop_reason"] not in {"stop", "end_turn"}:
                raise AIProviderError("The selected profile did not complete this answer.")
            if result["usage"]:
                usage = result["usage"][-1]
                on_usage(usage["input_tokens"], usage["output_tokens"])
            yield result["text"]
