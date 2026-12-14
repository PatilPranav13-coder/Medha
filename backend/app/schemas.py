from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

Mode = Literal["code", "research", "architecture", "engineering"]
BuildTarget = Literal["auto", "apple", "android", "windows", "cross_platform"]


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=200)
    consent: bool = False
    consent_version: str = Field(default="", max_length=64)


class UserLogin(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)


class UserView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    email: EmailStr
    plan: str
    created_at: datetime
    display_name: str
    share_new_messages: bool


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=4000)
    instructions: str = Field(default="", max_length=8000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=4000)
    instructions: str | None = Field(default=None, max_length=8000)


class ProjectView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    description: str
    instructions: str
    created_at: datetime
    updated_at: datetime


class ConversationSearch(BaseModel):
    q: str = Field(default="", max_length=160)
    project_id: str | None = None
    limit: int = Field(default=60, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", max_length=180)
    project_id: str | None = None
    mode: Mode = "code"
    model_name: str | None = None


class SummaryChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=180)


class ConversationView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    project_id: str | None
    title: str
    mode: str
    model_name: str
    created_at: datetime
    updated_at: datetime


class MessageCreate(BaseModel):
    contribute_to_pool: bool = Field(default=True, strict=True)
    content: str = Field(min_length=1, max_length=20000)
    mode: Mode | None = None
    model_name: str | None = None
    web_search: bool = False
    search_mode: Literal["auto", "always", "off"] | None = None
    build_target: BuildTarget = "auto"


class MessageEdit(BaseModel):
    content: str = Field(min_length=1, max_length=20000)


class ResendOptions(BaseModel):
    mode: Mode | None = None
    model_name: str | None = None
    web_search: bool = False
    search_mode: Literal["auto", "always", "off"] | None = None
    build_target: BuildTarget = "auto"


class MessageView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    role: str
    content: str
    model_name: str
    input_tokens: int | None
    output_tokens: int | None
    model_provider: str = ""
    model_version: str = ""
    latency_ms: int | None = None
    summary_used: bool = False
    memory_count: int = 0
    sources: list[dict[str, Any]]
    created_at: datetime


class DocumentView(BaseModel):
    id: str
    filename: str
    extension: str
    size_bytes: int
    created_at: datetime
    chunk_count: int = 0
    sha256: str | None = None
    source_url: str = ""
    license_label: str = ""
    original_available: bool = False
    training_allowed: bool = False


class MemoryCreate(BaseModel):
    label: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)
    project_id: str | None = None
    kind: Literal["semantic", "episodic", "preference", "decision", "project_fact", "technical"] = "semantic"
    importance: int = Field(default=3, ge=1, le=5)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = Field(default="user", min_length=1, max_length=160)
    valid_until: datetime | None = None

    @field_validator("valid_until")
    @classmethod
    def utc_expiry(cls, value: datetime | None) -> datetime | None:
        # SQLite stores wall times. Convert before losing a client's offset.
        if value is None:
            return None
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


class MemoryView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    project_id: str | None
    label: str
    content: str
    kind: str
    importance: int
    confidence: float
    source: str
    valid_until: datetime | None
    created_at: datetime
