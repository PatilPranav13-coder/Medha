"""Ephemeral context and content-free provenance for the Intelligence receipt."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.agent.service import clean
from app.intelligence.episodes import episodes, terms
from app.models import Project, User
from app.services.model_context import PromptBudget
from app.services.retrieval import ranked_memories
from safety.policy import wrap_untrusted_content


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["user", "project", "episode", "technical", "code"]
    origin: Literal["memory", "document", "lab", "factory", "task", "project", "preferences"]
    record_id: str
    chunk: int | None = None
    cost: int = 0
    compressed: bool = False
    # A private consistency check. Public receipts must not expose hashes of short private facts.
    preview_sha256: str | None = Field(default=None, exclude=True)


class Context(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    project_id: str | None
    memory_ids: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    items: list[Reference] = Field(default_factory=list)
    stage: Literal["preview", "selected"] = "preview"
    conflicts: int = 0
    budget: int = 0

    def for_storage(self) -> dict:
        data = self.model_dump()
        for item, stored in zip(self.items, data["items"], strict=True):
            if item.preview_sha256:
                stored["preview_sha256"] = item.preview_sha256
        return data

    def record(self, item: Reference) -> None:
        self.items.append(item)
        if item.origin == "memory":
            self.memory_ids.append(item.record_id)
        elif item.origin == "document" and item.record_id not in self.document_ids:
            self.document_ids.append(item.record_id)

    def document(self, source: dict, cost: int = 0) -> None:
        if not self.project_id:
            return
        base = f"/api/projects/{self.project_id}/research/citations/"
        url = source.get("url", "")
        if url.startswith(base) and (hit := re.fullmatch(r"([\w-]+)/([1-9]\d*)", url[len(base):])):
            self.record(Reference(kind="technical", origin="document", record_id=hit[1],
                                  chunk=int(hit[2]), cost=cost, preview_sha256=source.get("preview_sha256")))


@dataclass(frozen=True)
class Candidate:
    ref: Reference
    text: str
    label: str

    def fingerprint(self) -> str:
        fields = json.dumps([self.label, self.text], ensure_ascii=False, separators=(",", ":"))
        return sha256(fields.encode("utf-8")).hexdigest()

    def block(self, query: str, budget: PromptBudget, maximum: int) -> tuple[str, Reference] | None:
        """Shrink the value, never the label, JSON framing or trust boundary."""
        if maximum <= 0:
            return None
        prefix = self.ref.kind if self.ref.origin != "memory" else "memory"
        for size in (720, 360, 180, 96, 48):
            value = compress(self.text, query, size)
            raw = json.dumps({prefix: {"label": self.label, "value": value}},
                             ensure_ascii=False, separators=(",", ":"))
            block = wrap_untrusted_content("file", raw, max_chars=len(raw))
            cost = budget.cost(block)
            if cost <= maximum:
                return block, self.ref.model_copy(update={
                    "cost": cost, "compressed": self.ref.compressed or value != self.text})
            if len(self.text) <= 48:
                break
        return None


def compress(text: str, query: str, size: int) -> str:
    """Choose a verbatim window around the best matching sentence or code line."""
    if len(text) <= size:
        return text
    wanted = terms(query)
    best, center = -1, 0
    for part in re.finditer(r"[^.!?\n]+", text):
        score = len(wanted & terms(part[0]))
        if score > best:
            best, center = score, part.start()
            if score:
                match = next((m for m in re.finditer(r"\w+", part[0]) if m[0].casefold() in wanted), None)
                if match:
                    center += match.start()
    start = min(max(0, center - size // 3), len(text) - size)
    return ("… " if start else "") + text[start:start + size] + (" …" if start + size < len(text) else "")


def collect(db: Session, user: User, project: Project | None, query: str, *,
            vector: list[float] | None = None, factory: bool = False,
            history: bool = True) -> tuple[list[Candidate], int]:
    if project and project.user_id != user.id:
        raise ValueError("Invalid project context")
    project_id = project.id if project else None
    memories, conflicts = ranked_memories(db, user.id, project_id, query, limit=6, query_embedding=vector,
                                         focused=True, project_only=factory)
    candidates: list[Candidate] = []
    if project:
        text = "\n".join(filter(None, [project.name, project.description, project.instructions]))
        candidates.append(Candidate(Reference(kind="project", origin="project", record_id=project.id),
                                    text, "Project notes and preferences"))
    if not factory and (user.display_name or user.response_preferences):
        text = "\n".join(filter(None, [user.display_name, user.response_preferences]))
        candidates.append(Candidate(Reference(kind="user", origin="preferences", record_id="account"),
                                    text, "Preferred name and response preferences"))
    for memory in memories:
        # A generated app might later be shared. Never provide global account
        # details to its planner, even when a user preference matches.
        if factory and (not project_id or memory.project_id != project_id):
            continue
        kind = {"technical": "technical", "episodic": "episode"}.get(
            memory.kind, "project" if memory.project_id else "user")
        ref = Reference(kind=kind, origin="memory", record_id=memory.id)
        candidates.append(Candidate(ref, memory.content, f"{memory.kind}: {memory.label} (confidence {memory.confidence:g})"))
    if history and project_id:
        for item in episodes(db, user.id, project_id, query):
            ref = Reference(kind=item.kind, origin=item.origin, record_id=item.record_id, compressed=True)
            candidates.append(Candidate(ref, item.text, f"Previous {item.origin} {item.kind}"))
    if not candidates:
        return [], conflicts
    # Redact entire values before selecting windows. Redaction also knows the
    # operator's configured credential names. Keep free text out of receipts.
    sanitized = clean(db, [[c.text, c.label] for c in candidates])
    return [Candidate(c.ref, *values) for c, values in zip(candidates, sanitized)], conflicts


def allocate(candidates: list[Candidate], query: str, budget: PromptBudget, available: int,
             memory_limit: int) -> list[tuple[str, Reference]]:
    """Bound each group independently. Existing evidence and the question fit first."""
    remaining = {"memory": min(available, memory_limit), "profile": min(1024, available // 3),
                 "history": min(1024, available // 3) if memory_limit else 0}
    selected = []
    for item in candidates:
        origin = item.ref.origin
        group = "memory" if origin == "memory" else "profile" if origin in {"project", "preferences"} else "history"
        block = item.block(query, budget, min(remaining[group], available))
        if block:
            selected.append(block)
            remaining[group] -= block[1].cost
            available -= block[1].cost
    return selected
