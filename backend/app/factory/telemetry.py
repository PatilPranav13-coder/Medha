"""Recent deployment worker health and metrics from an authorized run view."""
import asyncio
import math
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean

from sqlalchemy import JSON, DateTime, Float, String, delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Mapped, mapped_column

from app.models import Base, new_id, utc_now

ROLES = ("coordinator", "builder")
INTERVAL = 10
ONLINE_WINDOW = timedelta(seconds=35)
RETENTION = timedelta(hours=24)


class FactoryWorkerHeartbeat(Base):
    __tablename__ = "factory_worker_heartbeats"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    role: Mapped[str] = mapped_column(String(20))
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    gpu_percent: Mapped[float | None] = mapped_column(Float)
    runtimes: Mapped[list | None] = mapped_column(JSON)


def _percent(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and 0 <= value <= 100 else None


def measured_gpu() -> float | None:
    """Measure the busiest visible device, when the host supplies instrumentation."""
    values = []
    for entry in Path("/sys/class/drm").glob("card[0-9]*/device/gpu_busy_percent"):
        try:
            value = _percent(entry.read_text(encoding="ascii").strip())
        except (OSError, UnicodeError):
            continue
        if value is not None:
            values.append(value)
    if not values and Path("/usr/bin/nvidia-smi").is_file():
        try:
            query = subprocess.run(["/usr/bin/nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, encoding="ascii", timeout=2, check=False,
                                   stdin=subprocess.DEVNULL, env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
            if query.returncode == 0:
                values = [v for line in query.stdout.splitlines() if (v := _percent(line)) is not None]
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            pass
    return max(values) if values else None


async def available_runtimes() -> list[str]:
    # Only a builder can inspect the local Docker daemon. The API reads recent leases.
    from app.core.config import settings
    from app.factory.profiles.registry import health
    from app.sandbox.runner import DockerRunner

    if not settings.sandbox_enabled:
        return []
    try:
        async with asyncio.timeout(12):
            status = await health(DockerRunner(docker_host=settings.sandbox_docker_host),
                                  include_pdf=True, include_server=True)
    except (OSError, TimeoutError, ValueError):
        return []
    return [item["profile"] for item in status["profiles"] if item["ready"]]


def record_heartbeat(db, role: str, worker_id: str, gpu_percent: float | None,
                     runtimes: list[str] | None = None) -> None:
    if role not in ROLES:
        raise ValueError("invalid_worker_role")
    now = utc_now()
    db.execute(delete(FactoryWorkerHeartbeat).where(FactoryWorkerHeartbeat.last_seen < now - RETENTION))
    db.merge(FactoryWorkerHeartbeat(id=worker_id, role=role, last_seen=now, gpu_percent=_percent(gpu_percent),
                                    runtimes=runtimes or []))
    db.commit()


async def heartbeat_loop(role, session_factory):
    if role not in ROLES:
        raise ValueError("invalid_worker_role")
    worker_id = new_id()

    def update_health(runtimes):
        with session_factory() as db:
            record_heartbeat(db, role, worker_id, measured_gpu(), runtimes)
    try:
        while True:
            try:
                runtimes = await available_runtimes() if role == "builder" else []
                writing = asyncio.create_task(asyncio.to_thread(update_health, runtimes))
                try:
                    await asyncio.shield(writing)
                except asyncio.CancelledError:
                    await asyncio.gather(writing, return_exceptions=True)
                    raise
            except OperationalError:
                # A transient database outage must not permanently stop the heartbeat.
                pass
            await asyncio.sleep(INTERVAL)
    finally:
        try:
            with session_factory() as db:
                db.execute(delete(FactoryWorkerHeartbeat).where(FactoryWorkerHeartbeat.id == worker_id))
                db.commit()
        except OperationalError:
            pass  # Expiry covers abrupt process and database shutdown.


def _utc(value: datetime) -> datetime:
    # SQLite omits tzinfo for DateTime columns. The stored timestamps are UTC.
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def worker_status(db):
    now = utc_now()
    rows = db.execute(select(FactoryWorkerHeartbeat.role, FactoryWorkerHeartbeat.last_seen,
                             FactoryWorkerHeartbeat.gpu_percent, FactoryWorkerHeartbeat.runtimes)
                      .where(FactoryWorkerHeartbeat.last_seen >= now - ONLINE_WINDOW,
                             FactoryWorkerHeartbeat.last_seen <= now + timedelta(seconds=2))).all()
    roles = {}
    for role in ROLES:
        dates = [_utc(r.last_seen) for r in rows if r.role == role]
        roles[role] = {"online": len(dates), "last_seen": max(dates).isoformat() if dates else None}
    roles["builder"]["runtimes"] = sorted({name for row in rows if row.role == "builder"
                                             for name in row.runtimes or []})
    values = [r.gpu_percent for r in rows if r.gpu_percent is not None]
    return {**roles, "gpu_utilisation": max(values) if values else None, "observed_at": now.isoformat()}


def _duration(attempt) -> float | None:
    if not attempt.get("started_at") or not attempt.get("completed_at"):
        return None
    start, end = (_utc(datetime.fromisoformat(attempt[k])) for k in ("started_at", "completed_at"))
    return max(0.0, (end - start).total_seconds())


def run_metrics(view, workers=None):
    """The caller resolves view via the authenticated project and run."""
    attempts, tasks = view.get("agents", []), view.get("tasks", [])
    durations = [s for a in attempts if (s := _duration(a)) is not None]
    counts = Counter(t["status"] for t in tasks)
    completed = {t["id"] for t in tasks if t["status"] == "completed"}
    tries = Counter((a["task_id"], a.get("revision")) for a in attempts if not a["task_id"].startswith("__"))
    usage = [view.get("plan", {}).get("usage", {}), *[t.get("result", {}).get("usage", {}) for t in tasks]]
    latencies = [u["latency_ms"] for u in usage if isinstance(u, dict)
                 and type(u.get("latency_ms")) in (int, float) and math.isfinite(u["latency_ms"]) and u["latency_ms"] >= 0]
    builds = Counter(b.get("status") for b in view.get("verification", {}).get("builds", []))
    attempted = builds["passed"] + builds["failed"]
    return {"active_agents": sum(a["status"] == "running" for a in attempts), "agent_runs": len(attempts),
            "queued_tasks": counts["pending"], "runnable_tasks": sum(
                t["status"] == "pending" and set(t.get("dependencies", [])) <= completed for t in tasks),
            "retries": sum(n - 1 for n in tries.values()), "completed_tasks": counts["completed"],
            "failed_tasks": counts["failed"], "blocked_tasks": counts["blocked"],
            "avg_execution_seconds": round(fmean(durations), 3) if durations else None,
            "avg_model_latency_ms": round(fmean(latencies), 1) if latencies else None,
            "gpu_utilisation": (workers or {}).get("gpu_utilisation"), "gpu_scope": "deployment",
            "tokens_used": view.get("tokens_used", 0), "reserved_tokens": view.get("tokens_reserved", 0),
            "unconfirmed_tokens": view.get("unconfirmed_tokens", 0), "builds_passed": builds["passed"],
            "builds_attempted": attempted, "builds_unavailable": builds["unavailable"],
            "build_success_rate": builds["passed"] / attempted if attempted else None}
