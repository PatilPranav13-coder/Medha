"""Plans describe a handoff. Only the existing execution system can authorize work."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.api import conversations
from app.core.config import settings
from app.factory import planning
from app.factory.router import RunRequest
from app.gateway.service import estimate_input_tokens
from app.gateway.types import GatewayRequest
from app.intelligence.contracts import Options, Plan, Workflow
from app.intelligence.routing import RouteUnavailable, select_profile
from app.intelligence.understanding import Intent, Task
from app.services import ai
from app.services.chat_evidence import pubmed_topic
from app.services.memory_capture import is_memory_instruction
from app.services.model_context import PromptBudget
from app.workflows import registry


@dataclass(frozen=True)
class Destination:
    workflow: Workflow
    steps: tuple[str, ...]
    available: bool = True


DESTINATIONS: dict[Intent, Destination] = {
    "chat": Destination("chat", ("Prepare private context", "Answer in a conversation")),
    "research": Destination("research", ("Find authorized evidence", "Check citations", "Report gaps")),
    "coding": Destination("code", ("Prepare coding context", "Draft code without executing it")),
    "software": Destination("factory", ("Queue a project plan", "Wait for owner approval",
                                        "Delegate to specialists", "Check the build report")),
    "engineering": Destination("engineering", ("Freeze Lab inputs", "Review and approve", "Verify calculation")),
    "simulation": Destination("simulation", ("Freeze Lab inputs", "Review and approve", "Check numerical error")),
    "robotics": Destination("robotics", ("Requires a registered robot simulator",), False),
    "os": Destination("os", ("Requires an isolated OS build and boot environment",), False),
    "aerospace": Destination("aerospace", ("Requires an approved aerospace simulator",), False),
    "training": Destination("training", ("Requires an authorized training worker and dataset",), False),
}


def gateway_enabled() -> bool:
    return os.environ.get("MEDHA_INTELLIGENCE_GATEWAY", "").strip().lower() in {"1", "true"}


def output_limit() -> int:
    return min(1024, settings.max_output_tokens)


def chat_mode(workflow: Workflow) -> str:
    return "research" if workflow == "research" else "code"


def classification_request(prompt: str, task: Task) -> GatewayRequest:
    return GatewayRequest([
        {"role": "system", "content": "Return the same structured classification. Only add exact prompt excerpts "
         "to requirements, constraints or acceptance_criteria. Do not change intent, capabilities, complexity or risk."},
        {"role": "user", "content": json.dumps({"prompt": prompt, "classification": task.model_dump()})},
    ], response_schema=Task.model_json_schema(), max_output_tokens=1024)


def chat_budget(window: int) -> PromptBudget:
    # The turn builder combines evidence into the user message. Reserve the
    # gateway's extra 256 tokens and framing once, using the same fit at preview.
    return PromptBudget(window - 256, output_limit(), template=320)


def select_plan(db: Session, user_id: str, task: Task, options: Options, prompt: str,
                *, safety: bool) -> Plan:
    if safety:
        return Plan(workflow="chat", provider="safety", plan=["Return the local safety response"])
    if is_memory_instruction(prompt):
        return Plan(workflow="chat", provider="memory", plan=["Save a private memory after confirmation"])
    dest = DESTINATIONS[task.intent]
    plan = Plan(workflow=dest.workflow, plan=list(dest.steps))

    def stop(reason: str, *, unsupported: bool = False) -> Plan:
        plan.status = "unsupported" if unsupported else "blocked"
        plan.reason = reason
        return plan

    if not dest.available:
        return stop(f"{dest.workflow}_environment_unavailable", unsupported=True)
    if options.tool_id and dest.workflow not in {"engineering", "simulation"}:
        return stop("tool_intent_mismatch")
    if dest.workflow in {"engineering", "simulation", "factory"} and not options.project_id:
        return stop("project_required")
    if dest.workflow in {"engineering", "simulation"}:
        if not 5 <= len(prompt) <= 2000:
            return stop("lab_objective_length")
        if not options.tool_id:
            return stop("choose_lab_tool_and_inputs")
        if ((dest.workflow == "simulation" and options.tool_id != "decay_ode")
                or (dest.workflow == "engineering" and options.tool_id == "decay_ode")):
            return stop("tool_intent_mismatch")
        # Only validate the registered shape here. Numerical execution belongs to Lab.
        try:
            registry.SCHEMAS[options.tool_id].model_validate(options.inputs)
        except ValueError:
            return stop("invalid_lab_inputs")
        plan.provider = "lab"
        return plan
    if pubmed_topic(prompt) is not None:
        plan.provider = "extractive"
        plan.plan = ["Check search permission", "Look up PubMed metadata only", "Cite matching titles"]
        return plan
    try:
        if dest.workflow == "factory":
            if len(prompt) < 10:
                return stop("describe_project_in_more_detail")
            body = RunRequest(description=prompt, platforms=options.platforms)
            messages = planning.planning_messages({**body.model_dump(), "revision": 1})
            schema = GatewayRequest(messages, response_schema=planning.response_schema())
            # Factory chooses the largest output that fits each profile and its
            # planner allocation. At least one output token must fit.
            profile = select_profile(
                db, user_id, "planning", estimate_input_tokens(GatewayRequest(messages)), 1,
                factory=True, schema_input_tokens=estimate_input_tokens(schema), run_token_limit=body.token_budget,
            )
        elif dest.workflow == "research" and not settings.research_synthesis:
            plan.provider = "extractive"
            return plan
        elif gateway_enabled():
            mode = chat_mode(dest.workflow)
            system = conversations.system_prompt().strip() + "\n\n" + conversations.MODE_INSTRUCTIONS[mode]
            if options.search_mode != "always":
                system += conversations.SEARCH_OFF_NOTICE
            estimate = estimate_input_tokens(GatewayRequest([
                {"role": "system", "content": system}, {"role": "user", "content": prompt}
            ]))
            framing = chat_budget(settings.chat_window)
            minimum = framing.template + framing.cost(system) + framing.cost(prompt)
            profile = select_profile(db, user_id, dest.workflow, max(minimum, estimate), output_limit())
        else:
            # Preserve the workspace's independent deployment model allowlist.
            plan.model_profile = ai.require_model()
            plan.provider = ai.settings.ai_provider
            return plan
        plan.model_profile = profile.id
        plan.provider = "gateway"
    except (RouteUnavailable, ai.AIConfigurationError) as exc:
        if dest.workflow == "research":
            plan.provider = "extractive"
        else:
            return stop(exc.code if isinstance(exc, RouteUnavailable) else "chat_model_unavailable")
    classifier = os.getenv("MEDHA_INTELLIGENCE_CLASSIFIER", "").strip()
    if classifier and plan.provider == "gateway":
        request = classification_request(prompt, task)
        try:
            selected = select_profile(db, user_id, "planning", estimate_input_tokens(request),
                                      request.max_output_tokens, profile_id=classifier, require_schema=True)
        except RouteUnavailable as exc:
            return stop(exc.code)
        plan.classifier_profile = selected.id
    return plan
