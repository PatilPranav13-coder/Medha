"""Preview only local, owner-scoped references. Routing never receives retrieved text."""
from sqlalchemy.orm import Session

from app.api.projects import get_owned_project
from app.core.config import settings
from app.intelligence.records import Context, collect
from app.intelligence.understanding import Task
from app.models import User
from app.services.chat_evidence import pubmed_topic
from app.services.retrieval import retrieve_context


async def references(db: Session, user_id: str, project_id: str | None, prompt: str,
                     task: Task, *, safety: bool) -> Context:
    project = get_owned_project(db, project_id, user_id) if project_id else None
    refs = Context(project_id=project_id)
    factory = task.intent == "software"
    if safety or pubmed_topic(prompt) is not None or task.intent not in {"chat", "coding", "research", "software"} or (factory and not project):
        return refs
    user = db.get(User, user_id)
    if not user:
        return refs
    candidates, refs.conflicts = collect(db, user, project, prompt, factory=factory)
    for candidate in candidates:
        if settings.memory_context_tokens or candidate.ref.origin in {"project", "preferences"}:
            if factory:
                candidate.ref.preview_sha256 = candidate.fingerprint()
            refs.record(candidate.ref)
    if project_id:
        for source in await retrieve_context(db, user_id, project_id, prompt, use_semantic=False, limit=5, pin=factory):
            refs.document(source)
    return refs
