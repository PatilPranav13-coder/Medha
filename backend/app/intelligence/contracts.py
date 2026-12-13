"""Private HTTP contracts. Only the server selects a model, plan and run."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.factory.router import Platform
from app.intelligence.understanding import Task

Workflow = Literal["chat", "research", "code", "factory", "engineering", "simulation",
                   "os", "robotics", "aerospace", "training"]
Status = Literal["planned", "blocked", "unsupported", "queued", "running", "awaiting_approval",
                 "completed", "failed", "cancelled", "paused"]
Tool = Literal["dc_resistor", "brayton_sweep", "decay_ode"]
Search = Literal["auto", "always", "off"]
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=36, pattern=r"^[a-zA-Z0-9_-]+$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Confirmation(Contract):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


class Options(Contract):
    project_id: Identifier | None = None
    search_mode: Search = "off"
    platforms: list[Platform] = Field(default_factory=lambda: ["web"], min_length=1, max_length=5)
    tool_id: Tool | None = None
    inputs: dict[Annotated[str, StringConstraints(min_length=1, max_length=32)],
                 float | int | Annotated[str, StringConstraints(max_length=64)]] = Field(
        default_factory=dict, max_length=8
    )

    @model_validator(mode="after")
    def explicit_inputs(self) -> Options:
        if self.inputs and not self.tool_id:
            raise ValueError("Choose a Lab tool for these inputs.")
        if len(set(self.platforms)) != len(self.platforms):
            raise ValueError("Choose each platform once.")
        return self


class Intake(Options, Confirmation):
    pass


class Context(Contract):
    project_id: str | None
    memory_ids: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)


class Plan(Contract):
    workflow: Workflow
    status: Status = "planned"
    reason: str | None = None
    model_profile: str | None = None
    provider: str | None = None
    classifier_profile: str | None = None
    plan: list[str]
    planning_version: str = "int-01.1"


class Usage(Contract):
    input_tokens: int | None = None
    output_tokens: int | None = None
    charged_tokens: int | None = None
    estimated_cost_usd: str | None = None
    tools: list[str] = Field(default_factory=list)
    gateway_calls: int = 0


class Evidence(Contract):
    kind: Literal["none", "message", "citations", "safety", "build", "lab"] = "none"
    passed: bool | None = None
    message_id: str | None = None
    source_numbers: list[int] = Field(default_factory=list)
    checks: int | None = None
    input_hash: str | None = None
    result_hash: str | None = None
    run_state: str | None = None


class Receipt(Plan):
    id: str
    task: Task
    project_id: str | None
    conversation_id: str | None
    run_id: str | None
    search_mode: Search
    platforms: list[Platform]
    tool_id: Tool | None
    context: Context
    answer: str | None = None
    usage: Usage
    verification: Evidence
