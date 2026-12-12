"""Measure local checkpoint fit for a real Factory prompt without calling an external service."""
from __future__ import annotations

import json

from app.factory.planning import planning_messages
from app.gateway.service import estimate_input_tokens
from app.gateway.types import GatewayRequest
from app.services import native_model

BRIEF = ("Build a task management application with registration, authentication, database persistence, "
         "project management, task creation, editing and dashboard.")


def measure() -> dict:
    messages = planning_messages({"description": BRIEF, "platforms": ["web"], "web_runtime": "typescript"})
    estimate = estimate_input_tokens(GatewayRequest(messages))
    report = {"version": 1, "mode": "native_planner_preflight", "ready": False,
              "gateway_input_estimate": estimate, "inference_executed": False}
    try:
        metadata = native_model.verify_native()
        budget = native_model.native_prompt_budget()
    except (OSError, ValueError, RuntimeError, ImportError):
        return {**report, "reason": "checkpoint_or_runtime_unavailable"}
    tokens = budget.template + sum(budget.cost(message["content"]) for message in messages)
    report.update(parameters=metadata["parameters"], checkpoint_sha256=metadata["checkpoint_sha256"],
                  context=budget.window, prompt_tokens=tokens, output_limit=budget.output)
    if budget.window < tokens + budget.output or budget.window <= estimate + 256:
        return {**report, "reason": "planner_context_too_small"}
    return {**report, "ready": True, "reason": "prompt_fits_only"}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ready"] else 1)
