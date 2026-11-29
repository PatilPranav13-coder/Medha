"""Owner-specific tool discovery; this endpoint never calls a tool."""
from fastapi import APIRouter
from sqlalchemy.orm import sessionmaker

from app.agent.router import CurrentUser, Db
from app.agent.tools.builtins import make_builtin_registry
from app.agent.tools.registry import RegistryRuntime

router = APIRouter(prefix="/api/agent/tools", tags=["agent tools"])


@router.get("")
def catalog(db: Db, user: CurrentUser) -> dict:
    # Use the authenticated request's database bind, including isolated test DBs.
    factory = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
    runtime = RegistryRuntime(make_builtin_registry(factory), factory)
    return {"tools": runtime.catalog(user.id)}
