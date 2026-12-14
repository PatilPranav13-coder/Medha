"""Understand the owner's prompt before any retrieved or model-authored content enters the plan."""
from __future__ import annotations

import re
import unicodedata
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.services.chat_evidence import pubmed_topic

Intent = Literal[
    "chat", "research", "coding", "software", "os", "robotics", "aerospace", "engineering", "simulation", "training"
]
Capability = Literal[
    "chat", "research", "code", "planning", "os", "robotics", "aerospace", "engineering", "simulation", "training"
]
Level = Literal["low", "medium", "high"]
MAX_PROMPT = 12_000
Excerpt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_PROMPT)]
Check = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Task(BaseModel):
    """Private task data. Free text describes the goal and confers no execution authority."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True)

    intent: Intent
    risk: Level
    complexity: Level
    capabilities: list[Capability] = Field(min_length=1, max_length=10)
    requirements: list[Excerpt] = Field(min_length=1, max_length=20, repr=False)
    constraints: list[Excerpt] = Field(max_length=20, repr=False)
    acceptance_criteria: list[Check] = Field(min_length=1, max_length=20, repr=False)


class _Policy(NamedTuple):
    capabilities: tuple[Capability, ...]
    risk: Level
    complexity: Level
    criterion: str


_POLICIES: dict[Intent, _Policy] = {
    "chat": _Policy(("chat",), "low", "low", "Answer the question in the requested format."),
    "research": _Policy(("research",), "low", "medium", "Cite sources for findings and identify gaps in evidence."),
    "coding": _Policy(("code",), "medium", "medium", "Provide the requested code and report which checks ran."),
    "software": _Policy(("planning", "code"), "medium", "high", "Build the project and pass the approved tests."),
    "os": _Policy(("os",), "high", "high", "Demonstrate boot in an isolated emulator."),
    "robotics": _Policy(("robotics",), "high", "high", "Verify the requested behaviour in a robot simulator."),
    "aerospace": _Policy(("aerospace",), "high", "high", "Check the design against simulator telemetry."),
    "engineering": _Policy(("engineering",), "medium", "medium", "Report assumptions, units and an independent check."),
    "simulation": _Policy(("simulation",), "medium", "high", "Compare numerical results against a reference."),
    "training": _Policy(("training",), "high", "high", "Report training provenance and held-out evaluation metrics."),
}


def _intent(text: str) -> Intent:
    def has(pattern: str) -> bool:
        return re.search(rf"\b(?:{pattern})\b", text) is not None

    build = has("build|develop|design|create|make|implement|scaffold|generate|write|program|prototype|construct")
    action = build or has("run|simulate|test|control|operate|deploy|boot|launch|fly|configure|pilot")
    # Check requested execution environments before general words such as Python,
    # application or simulation. A topic mention alone need not request a worker.
    if action and has("aerospace|drones?|uav|quadcopter|aircraft|satellite|spacecraft|flight controller|px4"):
        return "aerospace"
    if action and has("robots?|robotics?|rover|ros ?2|gazebo"):
        return "robotics"
    if action and has(
        r"operating systems?|os(?!\.\w| module)|kernel|bootloader|linux (?:image|distribution|distro)|buildroot|qemu"
    ):
        return "os"
    training = has("train|retrain|pre ?train|fine ?tune") or has("training|fine tuning") and has("run|start|perform")
    if training and has("models?|llms?|neural net(?:work)?|transformer|classifier|dataset|gpt"):
        return "training"
    if has("simulate|integrate|solve|run|perform|conduct|build|create") and has(
        "simulate|simulation|simulator|ode|differential equations?|monte carlo|rk4"
    ):
        return "simulation"
    if has("voltage|power|current|resistance|resistor") and re.search(r"\d\s*(?:[kmµμ]?[vawω]|ohms?)\b", text):
        return "engineering"
    if build and (
        has("full stack|multi file|software project|web app")
        or has("front ?end") and has("back ?end")
        or has("web ?site|apps?|applications?|dashboard|platform") and not has("script|function|utility")
    ):
        return "software"
    if has("debug|refactor|unit tests?|code review") or (build or has("fix|repair")) and has(
        "code|program|snippet|script|function|class|cli|utility|python|javascript|typescript|rust|sql|api|bug|parser"
    ):
        return "coding"
    if has("calculate|compute|estimate|determine|solve for|engineering calculation|fit (?:a )?linear regression"):
        return "engineering"
    if has("brayton|csv summary|linear regression") and has("compare|run|perform|fit|summarize|analy[sz]e"):
        return "engineering"
    if has(
        "research|investigate|literature review|search the web|look up|find (?:latest|recent)|papers?|studies|"
        "peer reviewed|sources?|citations?|cite"
    ):
        return "research"
    return "chat"


_CLAUSE = re.compile(
    r"[\r\n;]+|(?<=[.!?])\s+|(?:,\s*|(?<!\s)\s+and\s+)"
    r"(?=add|include|support|use|write|test|verify|ensure|without|no\b)",
    re.I,
)
_CONSTRAINT = re.compile(
    r"\b(?:constraints?|must|only|without|no|avoid|offline|under|within|at most|at least|limited to|using|use)\b", re.I
)
_ACCEPTANCE = re.compile(r"\b(?:acceptance|done when|verify|ensure|test that|must pass|should return|expected)\b", re.I)
_HEADING = re.compile(r"(requirements?|constraints?|acceptance(?: criteria)?)\s*:", re.I)


def _details(parts: list[str]) -> tuple[list[str], list[str], list[str]]:
    requirements, constraints, criteria = [], [], []
    section = ""
    for part in parts:
        heading = _HEADING.fullmatch(part)
        if heading:
            section = heading[1].casefold()
            continue
        constraint = section.startswith("constraint") or _CONSTRAINT.search(part)
        check = section.startswith("acceptance") or _ACCEPTANCE.search(part)
        if constraint:
            constraints.append(part)
        if check:
            criteria.append(part)
        if not constraint and not check:
            requirements.append(part)
    return requirements or parts, constraints, criteria


def _baseline(prompt: str) -> Task:
    text = re.sub(r"[\s_‐‑–—-]+", " ", unicodedata.normalize("NFKC", prompt).casefold())
    # A paper about building a simulator is a lookup, never a request to run one.
    intent: Intent = "research" if pubmed_topic(prompt) is not None else _intent(text)
    policy = _POLICIES[intent]
    # Keep the original wording, including units and identifiers. A final long
    # clause retains the remainder of a brief instead of discarding extra steps.
    parts = [item.strip() for item in _CLAUSE.split(prompt, maxsplit=19) if item.strip()] or [prompt]
    requirements, constraints, criteria = _details(parts)
    high_risk = re.search(r"\b(?:production|hardware|deploy|delete|erase|credentials|high voltage)\b", text)
    return Task(
        intent=intent,
        risk="high" if high_risk else policy.risk,
        complexity="high" if len(parts) >= 4 or len(prompt) > 1000 else policy.complexity,
        capabilities=list(policy.capabilities),
        requirements=requirements,
        constraints=constraints,
        acceptance_criteria=criteria or [policy.criterion],
    )


def classify(prompt: str, proposal: dict | None = None) -> Task:
    """Allow structured suggestions to add grounded details without replacing owner requirements."""
    if type(prompt) is not str or not 1 <= len(prompt) <= MAX_PROMPT or not prompt.strip() or "\x00" in prompt:
        raise ValueError("invalid_task_prompt")
    try:
        baseline = _baseline(prompt.strip())
    except ValidationError:
        raise ValueError("invalid_task_prompt") from None
    if proposal is None:
        return baseline
    if type(proposal) is not dict:
        raise ValueError("invalid_task_proposal")
    try:
        candidate = Task.model_validate(proposal)
        merged = baseline.model_dump()
        for key, values in candidate.model_dump().items():
            if key in {"requirements", "constraints", "acceptance_criteria"}:
                for item in values:
                    if item not in merged[key]:
                        if item not in prompt:
                            raise ValueError("invalid_task_proposal")
                        merged[key].append(item)
            elif merged[key] != values:
                raise ValueError("invalid_task_proposal")
        return Task.model_validate(merged)
    except ValidationError:
        # Validation messages can contain model text or unrecognized property names.
        raise ValueError("invalid_task_proposal") from None
