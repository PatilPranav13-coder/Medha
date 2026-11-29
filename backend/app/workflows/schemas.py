from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=2000)]
    hypothesis: str = Field(default="", max_length=2000)
    protocol: str = Field(default="", max_length=4000)
    variables: dict[ShortText, ShortText] = Field(default_factory=dict, max_length=16)
    assumptions: list[ShortText] = Field(default_factory=list, max_length=20)
    tool_id: str = Field(min_length=1, max_length=64)
    inputs: dict[str, Any] = Field(default_factory=dict)
    document_id: str | None = Field(default=None, min_length=1, max_length=36)


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class RunView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    project_id: str
    parent_run_id: str | None
    objective: str
    hypothesis: str
    protocol: str
    variables: dict[str, str]
    assumptions: list[str]
    tool_id: str
    tool_version: str
    tool_source_hash: str
    inputs: dict[str, Any]
    input_hash: str
    source: dict[str, Any]
    status: str
    evidence_level: str
    steps: list[dict[str, Any]]
    events: list[dict[str, Any]]
    result: dict[str, Any] | None
    result_hash: str | None
    environment: dict[str, str]
    error_code: str | None
    elapsed_ms: float | None
    created_at: datetime
    approved_at: datetime | None
    completed_at: datetime | None

    @field_validator("created_at", "approved_at", "completed_at")
    @classmethod
    def present_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
