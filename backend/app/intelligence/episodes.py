"""Rank compact project outcomes. Raw prompts, tool payloads and logs stay in their original stores."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from app.agent.service import clean, content_hash
from app.factory.builds import source_digest, source_zip
from app.factory.graph import verification_passed
from app.factory.models import FactoryRun
from app.factory.repair import CAUSES
from app.intelligence.models import IntelligenceTask
from app.models import Project
from app.workflows.models import ResearchRun

_STOP = frozenset("the how what which does and can build make for this that with our project using please "
                  "explain from previous last about could would write create did have tell show".split())


@dataclass(frozen=True)
class Excerpt:
    kind: Literal["episode", "code"]
    origin: Literal["lab", "factory", "task"]
    record_id: str
    text: str


def terms(value: str) -> set[str]:
    return set(re.findall(r"[^\W_]{3,}", value.casefold())) - _STOP


def verified_build(run: FactoryRun) -> bool:
    """Receipts and project history must describe the same verified source archive."""
    digest = run.verification.get("source_sha256")
    if not digest or not run.platforms or not verification_passed(run.verification, run.platforms):
        return False
    try:
        return digest == source_digest(source_zip(run.files))
    except (ValueError, TypeError, UnicodeError):
        return False


def _best_code(db: Session, files: dict[str, str], wanted: set[str]) -> tuple[int, str]:
    # Select locally, then redact the complete file before taking a window.
    # Splitting a credential across an excerpt boundary could defeat redaction.
    best, path = 0, ""
    remaining = 96_000
    for name in sorted(files):
        if remaining <= 0:
            break
        text = files[name][:min(remaining, 16_000)]
        remaining -= len(text)
        score = len(wanted & terms(name + " " + text))
        if score > best:
            best, path = score, name
    if not path:
        return 0, ""
    safe_path, safe_text = clean(db, [path, files[path]])
    lines = safe_text[:16_000].splitlines()
    if not lines:
        return 0, ""
    index = max(range(len(lines)), key=lambda n: len(wanted & terms(lines[n])))
    start = max(0, index - 1) if index and len(lines[index - 1]) <= 90 else index
    return best, f"{safe_path} L{start + 1} (excerpt)\n" + "\n".join(lines[start:start + 7])[:400]


def episodes(db: Session, user_id: str, project_id: str | None, query: str) -> list[Excerpt]:
    wanted = terms(query)
    recent = bool(re.search(
        r"\b(?:(?:last|previous|latest|recent) (?:run|task|experiment|build|failure|attempt)|"
        r"where (?:we|i) left off|what went wrong)\b", query, re.IGNORECASE))
    if not project_id or not (wanted or recent) or not db.scalar(select(Project.id).where(
            Project.id == project_id, Project.user_id == user_id)):
        return []
    candidates: list[tuple[int, str, Excerpt]] = []

    def offer(score: int, timestamp: str, item: Excerpt) -> None:
        if score or recent:
            candidates.append((score, timestamp, item))
    labs = db.scalars(select(ResearchRun).where(
        ResearchRun.project_id == project_id, ResearchRun.user_id == user_id,
        ResearchRun.status.in_(("completed", "failed")),
    ).options(load_only(ResearchRun.created_at, ResearchRun.tool_id, ResearchRun.objective, ResearchRun.status, ResearchRun.result,
                        ResearchRun.result_hash)).order_by(ResearchRun.created_at.desc(), ResearchRun.id).limit(12))
    for lab in labs:
        score = len(wanted & terms(lab.tool_id + " " + lab.objective))
        if not score and not recent:
            continue
        summary = f"Lab {lab.tool_id} failed. No validated result."
        if lab.status == "completed":
            result = lab.result or {}
            if (result.get("verification", {}).get("passed") is not True
                    or not lab.result_hash or lab.result_hash != content_hash(result)):
                continue
            metrics = [f"{key}={value}" for key, value in result.get("metrics", {}).items()
                       if re.fullmatch(r"[A-Za-z0-9_]{1,48}", key)
                       and type(value) in (float, int) and math.isfinite(value)]
            summary = f"Lab {lab.tool_id} passed checks. " + ", ".join(metrics[:4])
        offer(score, lab.created_at.isoformat(), Excerpt("episode", "lab", lab.id, summary))

    runs = db.scalars(select(FactoryRun).where(
        FactoryRun.project_id == project_id, FactoryRun.user_id == user_id,
        FactoryRun.status.in_(("completed", "failed", "blocked")),
    ).options(load_only(FactoryRun.updated_at, FactoryRun.description, FactoryRun.platforms, FactoryRun.status, FactoryRun.revision,
                        FactoryRun.repair_rounds, FactoryRun.verification))
        .order_by(FactoryRun.updated_at.desc(), FactoryRun.id).limit(6))
    inspected = 0
    for run in runs:
        score = len(wanted & terms(run.description + " " + " ".join(run.platforms)))
        summary = f"App Developer revision {run.revision} ({', '.join(run.platforms)})"
        if run.status == "completed":
            # Bound archive validation work even for large projects.
            if inspected >= 2:
                continue
            inspected += 1
            if not verified_build(run):
                continue
            summary += f" passed build checks after {run.repair_rounds} repair rounds."
            # A passing build binds the files. Its approved plan describes
            # intended technologies, without proving what was installed.
            stack = [name for name in run.plan.get("stack", [])[:10]
                     if isinstance(name, str) and re.fullmatch(r"[\w.+# /-]{1,48}", name)]
            if stack:
                stack_terms = terms(" ".join(stack)) | {"framework", "architecture", "stack", "backend", "frontend"}
                score += len(wanted & stack_terms)
                summary += " Declared stack: " + ", ".join(stack)[:180] + "."
            matches, code = _best_code(db, run.files, wanted)
            if matches:
                offer(matches, run.updated_at.isoformat(), Excerpt("code", "factory", run.id, code))
        else:
            summary += f" {run.status} after {run.repair_rounds} repair rounds. No verified build."
        # Only report categories from the existing diagnostic vocabulary.
        # Raw failure messages may contain generated code or personal data.
        failed = run.prior_verification if run.status == "completed" else run.verification
        categories = sorted({error["category"] for check in failed.get("checks", [])
                             if isinstance(check, dict) and check.get("status") == "failed"
                             and isinstance(error := check.get("error"), dict)
                             and isinstance(error.get("category"), str) and error["category"] in CAUSES})
        if categories:
            summary += " Earlier failed checks: " + ", ".join(categories) + "."
            score += len(wanted.intersection(categories))
        offer(score, run.updated_at.isoformat(), Excerpt("episode", "factory", run.id, summary))

    tasks = db.scalars(select(IntelligenceTask).where(
        IntelligenceTask.user_id == user_id, IntelligenceTask.project_id == project_id,
        IntelligenceTask.status.in_(("completed", "failed")), IntelligenceTask.factory_id.is_(None),
        IntelligenceTask.lab_id.is_(None),
    ).order_by(IntelligenceTask.updated_at.desc(), IntelligenceTask.id).limit(16))
    for task in tasks:
        intent = task.classification.get("intent")
        if intent not in {"chat", "coding", "research"} or task.routing.get("provider") in {"safety", "memory"}:
            continue
        matches = wanted & terms(" ".join(task.classification.get("requirements", [])))
        if matches or recent:
            # Only echo topics already in this query. A prior reply is not a fact.
            topics = ", ".join(sorted(matches)[:5])[:96]
            subject = f" on {topics}" if topics else ""
            offer(len(matches), task.updated_at.isoformat(), Excerpt("episode", "task", task.id,
                  f"Earlier {intent} task{subject}: {task.status}. Answer unverified."))
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [item for _, _, item in candidates[:4]]
