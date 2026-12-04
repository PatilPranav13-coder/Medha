from __future__ import annotations

import time
import logging
import uuid
from collections import deque
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api import auth, conversations, memories, papers, platform, projects, reports, research, workspaces
from app.api.dependencies import get_current_user
from app.core.config import settings
from app.core.middleware import RequestSizeLimitMiddleware
from app.db import SessionLocal, init_db
from app.models import AuditEvent, User
from app.services.ai import ChatReadiness, model_catalog, warm_default_model
from app.workflows.router import catalog_router, router as runs_router
from app.studio.router import router as studio_router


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
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)
app.include_router(auth.router)
app.include_router(workspaces.router)
app.include_router(conversations.router)
app.include_router(projects.router)
app.include_router(memories.router)
app.include_router(papers.router)
app.include_router(research.router)
app.include_router(reports.router)
app.include_router(platform.router)
app.include_router(catalog_router)
app.include_router(runs_router)
app.include_router(studio_router)

_rate_windows: dict[str, deque[float]] = {}
_rate_lock = Lock()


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
        else "papers" if path == "/api/papers/search"
        else "chat" if "/messages" in path and path.startswith("/api/conversations/")
        else None
    )
    if request.method == "POST" and scope:
        client_ip = request.client.host if request.client else "unknown"
        bucket = f"{client_ip}:{scope}"
        now = time.monotonic()
        limit = 30 if scope == "chat" else 10
        with _rate_lock:
            # The initial single-process limiter is deliberately bounded. Multi-instance
            # deployments must replace it with a shared gateway/Redis limiter.
            if len(_rate_windows) > 10_000:
                for key in list(_rate_windows)[:1000]:
                    if not _rate_windows[key] or now - _rate_windows[key][-1] >= 60:
                        del _rate_windows[key]
                if len(_rate_windows) > 10_000:
                    return JSONResponse(status_code=429, content={"detail": "Request capacity reached. Try again shortly."})
            timestamps = _rate_windows.setdefault(bucket, deque())
            while timestamps and now - timestamps[0] >= 60:
                timestamps.popleft()
            if len(timestamps) >= limit:
                return JSONResponse(status_code=429, content={"detail": "Too many requests. Wait a minute and try again."})
            timestamps.append(now)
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
    if user_id and request.method in {"POST", "PATCH", "PUT", "DELETE"}:
        params = request.path_params
        try:
            with SessionLocal() as audit_db:
                audit_db.add(AuditEvent(user_id=user_id, action=request.method + " " + route_name,
                    resource_type=path.split("/")[2][:60],
                    resource_id=str(params.get("project_id", params.get("conversation_id", "")))[:100],
                    status_code=response.status_code, request_id=request_id))
                audit_db.commit()
        except Exception:
            logging.getLogger("medha.requests").error("audit_write_failed request=%s", request_id)
    return response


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
def models(_user: User = Depends(get_current_user)) -> dict:
    return model_catalog()
