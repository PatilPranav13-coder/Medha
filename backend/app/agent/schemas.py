from __future__ import annotations

import json
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Criterion(StrictModel):
    description: str = Field(min_length=1, max_length=2000)
    verifier: Literal["tests_pass", "numeric_check", "citation_check", "schema_check", "consistency_check", "code_review_check", "reproduction_check"]
    arguments: dict = Field(default_factory=dict)

    @field_validator("arguments")
    @classmethod
    def bounded_arguments(cls, value):
        if len(json.dumps(value, allow_nan=False).encode()) > 16_384:
            raise ValueError("Criterion arguments are too large.")
        return value


class RunBounds(StrictModel):
    max_steps: int = Field(default=40, ge=2, le=200, strict=True)
    max_seconds: int = Field(default=900, ge=1, le=86_400, strict=True)
    max_tokens: int = Field(default=50_000, ge=1, le=1_000_000, strict=True)
    max_cost_usd: Decimal = Field(default=Decimal("1"), ge=0, le=1000, allow_inf_nan=False)
    max_output_tokens: int = Field(default=1024, ge=32, le=16_384, strict=True)
    max_tool_calls_per_tool: int = Field(default=8, ge=1, le=50, strict=True)
    max_repairs: int = Field(default=2, ge=0, le=5, strict=True)


class RunCreate(StrictModel):
    goal: str = Field(min_length=1, max_length=12_000)
    project_id: str | None = Field(default=None, max_length=36)
    acceptance_criteria: list[Criterion] = Field(default_factory=list, max_length=20)
    bounds: RunBounds = Field(default_factory=RunBounds)
    task_type: Literal["research", "code"] = "research"
    profile_id: str | None = Field(default=None, min_length=1, max_length=80)
    tool_allowlist: list[str] = Field(default_factory=list, max_length=64)
    preapproved_tools: list[str] = Field(default_factory=list, max_length=64)

    @field_validator("tool_allowlist", "preapproved_tools")
    @classmethod
    def tool_names(cls, values):
        import re
        if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) for name in values):
            raise ValueError("Invalid tool name.")
        return sorted(set(values))

    @model_validator(mode="after")
    def explicit_preapproval(self):
        if not set(self.preapproved_tools) <= set(self.tool_allowlist):
            raise ValueError("Preapproved tools must be in the run allowlist.")
        return self


class ApprovalRequest(StrictModel):
    approval_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    acceptance_criteria: list[Criterion] | None = Field(default=None, min_length=1, max_length=20)
