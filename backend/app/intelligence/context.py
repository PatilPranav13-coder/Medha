"""Owner-scoped candidates for preview. No text enters routing or tool arguments."""
from sqlalchemy.orm import Session

from app.api.projects import get_owned_project
from app.intelligence.contracts import Context
from app.intelligence.understanding import Task
from app.services.chat_evidence import pubmed_topic
from app.services.retrieval import retrieve_memories, search_evidence


async def references(db: Session, user_id: str, project_id: str | None, prompt: str,
                     task: Task, *, safety: bool) -> Context:
    if project_id:
        get_owned_project(db, project_id, user_id)
    refs = Context(project_id=project_id)
    if safety or pubmed_topic(prompt) is not None or task.intent not in {"chat", "coding", "research"}:
        return refs
    # Use the same lexical retrievers without embedding or searching the web.
    # Dispatch rechecks current permissions and fits full records to its budget.
    refs.memory_ids = [m.id for m in retrieve_memories(db, user_id, project_id, prompt, limit=4)]
    if project_id:
        results = await search_evidence(db, user_id, project_id, prompt, use_semantic=False, limit=5)
        refs.document_ids = list(dict.fromkeys(p["document_id"] for p in results["passages"]))
    return refs
