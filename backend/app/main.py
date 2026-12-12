from __future__ import annotations

import time
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask
from starlette.types import ASGIApp, Receive, Scope, Send

from app.api import account, auth, billing, conversations, library, memories, papers, platform, projects, reports, research, workspaces
from app.api.dependencies import get_current_user
from app.core.config import Settings, settings
from app.core.middleware import RequestSizeLimitMiddleware
from app.db import SessionLocal, get_db, init_db
from app.models import AuditEvent, User
from app.services.ai import ChatReadiness, model_catalog, warm_default_model
from app.services.retrieval import EvidenceIntegrityError, EvidenceLimitError
from app.workflows.router import catalog_router, router as runs_router
from app.studio.router import router as studio_router
from app.factory.events import router as factory_events_router
from app.factory.router import router as factory_router
from app.gateway.profiles import profile_view, profiles_for
from app.agent.router import router as agent_router
from app.agent.tools.router import router as agent_tools_router
from app.agent.tools import models as agent_tool_models  # noqa: F401
from app.agent.verify import models as verification_models  # noqa: F401
from app.sandbox import models as sandbox_models  # noqa: F401 - metadata only, no execution in the API
from safety import RateLimitExceeded, TokenBucketLimiter


def workspace_rate_limits(config: Settings) -> dict[str, TokenBucketLimiter]:
    rates = {
        "auth": config.auth_requests_per_ip_per_minute,
        "papers": 10,
        "generation": 10,
        "chat": config.chat_requests_per_ip_per_minute,
        "chat_user": config.chat_requests_per_user_per_minute,
    }
    # Separate budgets let many authenticated accounts share a campus network.
    # Divide the bounded storage across all request types in this worker.
    return {scope: TokenBucketLimiter(rate, rate / 60, max_buckets=10_000 // len(rates), retain_active=True)
            for scope, rate in rates.items()}


@asynccontextmanager
async def lifespan(application: FastAPI):
    if len(settings.auth_secret.encode("utf-8")) < 32 or settings.auth_secret.startswith("replace-with-"):
        raise RuntimeError("Set MEDHA_AUTH_SECRET to a unique secret of at least 32 bytes before starting Medha.")
    if settings.environment == "production" and not settings.cookie_secure:
        raise RuntimeError("Set MEDHA_COOKIE_SECURE=true when MEDHA_ENV=production.")
    init_db()
    application.state.chat_readiness = ChatReadiness()
    if settings.require_chat:
        await warm_default_model()
    yield


app = FastAPI(title="Medha Research and Engineering Lab", version="0.2.0", lifespan=lifespan)
app.state.rate_limits = workspace_rate_limits(settings)
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)
app.include_router(auth.router)
app.include_router(account.router)
app.include_router(billing.router)
app.include_router(workspaces.router)
app.include_router(conversations.router)
app.include_router(projects.router)
app.include_router(library.router)
app.include_router(memories.router)
app.include_router(papers.router)
app.include_router(research.router)
app.include_router(reports.router)
app.include_router(platform.router)
app.include_router(catalog_router)
app.include_router(runs_router)
app.include_router(studio_router)
app.include_router(factory_router)
app.include_router(factory_events_router)
app.include_router(agent_router)
app.include_router(agent_tools_router)

@app.exception_handler(EvidenceIntegrityError)
async def invalid_evidence(_request: Request, _error: EvidenceIntegrityError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": "Cannot verify the indexed passages. Re-index the files."})


@app.exception_handler(EvidenceLimitError)
async def evidence_limit(_request: Request, error: EvidenceLimitError) -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": str(error)})


@app.exception_handler(RateLimitExceeded)
async def rate_limited(_request: Request, error: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": "Too many requests. Try again shortly."},
                        headers={"Retry-After": str(error.retry_after), "Cache-Control": "no-store"})


def _write_audit(user_id: str, action: str, resource_type: str, resource_id: str,
                 status_code: int, request_id: str) -> None:
    try:
        with SessionLocal.begin() as db:
            db.add(AuditEvent(user_id=user_id, action=action, resource_type=resource_type,
                              resource_id=resource_id, status_code=status_code, request_id=request_id))
    except Exception:
        logging.getLogger("medha.requests").error("audit_write_failed request=%s", request_id)


class AuditAfterRequest:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.app(scope, receive, send)
        finally:
            # A full pool could deadlock if every request waited for a second
            # connection to write its audit before returning its first connection.
            task = scope.get("state", {}).pop("audit_task", None)
            if task is not None:
                await task()


@app.middleware("http")
async def request_guards(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    started = time.monotonic()
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") not in settings.cors_origins and request.method not in {"GET", "HEAD", "OPTIONS"}:
        return JSONResponse(status_code=403, content={"detail": "Request origin is not allowed."})
    if request.method not in {"GET", "HEAD", "OPTIONS"} and not origin and request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse(status_code=403, content={"detail": "Cross-site mutation is not allowed."})

    path = request.url.path
    scope = (
        "auth" if path in {"/api/auth/login", "/api/auth/register"}
        else "generation" if path.startswith("/api/projects/") and path.endswith("/library/generate")
        else "papers" if path == "/api/papers/search"
        else "chat" if "/messages" in path and path.startswith("/api/conversations/")
        else None
    )
    if request.method == "POST" and scope:
        client_ip = request.client.host if request.client else "unknown"
        try:
            request.app.state.rate_limits[scope].consume(client_ip)
        except RateLimitExceeded as error:
            return await rate_limited(request, error)
        request.state.limit_chat_user = scope == "chat"
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    route = request.scope.get("route")
    route_name = getattr(route, "path", "unmatched")
    logging.getLogger("medha.requests").info("request=%s method=%s route=%s status=%s duration_ms=%s",
        request_id, request.method, route_name, response.status_code, int((time.monotonic() - started) * 1000))
    user_id = getattr(request.state, "user_id", None)
    if user_id and path != "/api/conversations/search" and request.method in {"POST", "PATCH", "PUT", "DELETE"}:
        params = request.path_params
        # BackgroundTask dispatches this synchronous function to the thread pool.
        # Bind only metadata so a cancelled stream cannot retain an ORM session.
        request.state.audit_task = BackgroundTask(
            _write_audit, user_id, request.method + " " + route_name, path.split("/")[2][:60],
            str(params.get("project_id", params.get("conversation_id", "")))[:100], response.status_code, request_id,
        )
    return response


# Outermost middleware also runs cleanup for a disconnected streaming response.
app.add_middleware(AuditAfterRequest)


@app.get("/healthz")
@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


def database_ready() -> bool:
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@app.get("/health/ready")
def ready(database: bool = Depends(database_ready)) -> dict[str, str]:
    if not database:
        raise HTTPException(status_code=503, detail="Database is not ready.")
    return {"status": "ready"}


@app.get("/readyz")
async def chat_ready(request: Request, database: bool = Depends(database_ready)) -> JSONResponse:
    chat = await request.app.state.chat_readiness.check() if database else "unchecked"
    available = database and chat in {"registered", "loaded"}
    return JSONResponse(
        {"status": "ready" if available else "unavailable", "database": "ready" if database else "unavailable",
         "chat": chat},
        status_code=200 if available else 503, headers={"Cache-Control": "no-store"},
    )


@app.get("/api/models")
def models(_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    catalog = model_catalog()
    if settings.agent_enabled:
        catalog["gateway"] = {"enabled": True, "frontier_enabled": settings.frontier_enabled,
                              "profiles": [profile_view(row) for row in profiles_for(db, _user.id)]}
    return catalog
