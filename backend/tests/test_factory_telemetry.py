import asyncio
from datetime import timedelta

from app.db import SessionLocal
from app.factory import telemetry as tm
from app.models import utc_now


def test_health_keeps_worker_identity_private_and_prunes_stale_measurements(client):
    with SessionLocal() as db:
        now = utc_now()
        db.add(tm.FactoryWorkerHeartbeat(id="obsolete", role="builder", last_seen=now - timedelta(days=2), gpu_percent=90))
        db.add(tm.FactoryWorkerHeartbeat(id="offline", role="builder", last_seen=now - timedelta(minutes=3), gpu_percent=90))
        db.commit()
        tm.record_heartbeat(db, "builder", "recent", 49)
        tm.record_heartbeat(db, "coordinator", "another", float("nan"))
        tm.record_heartbeat(db, "builder", "recent", 41)
        report = tm.worker_status(db)
        assert report["builder"]["online"] == report["coordinator"]["online"] == 1
        assert report["gpu_utilisation"] == 41 and "+00:00" in report["builder"]["last_seen"]
        assert db.get(tm.FactoryWorkerHeartbeat, "obsolete") is None
        assert not any(word in str(report) for word in ("obsolete", "offline", "recent", "another"))


def test_metrics_use_one_authorized_view_and_actual_samples(client):
    with SessionLocal() as db:
        health = tm.worker_status(db)
    assert health["gpu_utilisation"] is None and health["coordinator"]["last_seen"] is None
    view = {"tasks": [{"id": "ui", "status": "completed", "result": {"usage": {"latency_ms": 40}}},
                      {"id": "server", "status": "pending", "dependencies": ["ui"]}],
            "agents": [{"task_id": "ui", "status": "completed", "revision": 1,
                        "started_at": "2025-01-01T09:00:00+02:00", "completed_at": "2025-01-01T07:00:02+00:00"},
                       {"task_id": "ui", "status": "failed", "revision": 1}],
            "tokens_used": 24, "verification": {"builds": [{"status": "passed"}, {"status": "unavailable"}]}}
    metrics = tm.run_metrics(view, health)
    assert metrics["retries"] == metrics["queued_tasks"] == metrics["runnable_tasks"] == 1
    assert metrics["avg_execution_seconds"] == 2 and metrics["avg_model_latency_ms"] == 40
    assert metrics["build_success_rate"] == 1 and metrics["builds_unavailable"] == 1
    assert metrics["tokens_used"] == 24 and tm.run_metrics({})["build_success_rate"] is None


def test_heartbeat_loop_registers_and_removes_only_its_process(client, monkeypatch):
    monkeypatch.setattr(tm, "measured_gpu", lambda: None)
    async def check():
        task = asyncio.create_task(tm.heartbeat_loop("coordinator", SessionLocal))
        for _ in range(150):
            with SessionLocal() as db:
                status = tm.worker_status(db)
            if status["coordinator"]["online"]:
                break
            await asyncio.sleep(.01)
        assert status["coordinator"]["online"] == 1 and status["gpu_utilisation"] is None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        with SessionLocal() as db:
            assert tm.worker_status(db)["coordinator"]["online"] == 0
    asyncio.run(check())


def test_only_model_workers_use_the_configured_assignment_timeout(monkeypatch):
    from dataclasses import replace
    import pytest
    from app.factory import worker

    seen = []
    async def record(*_callbacks, phases, timeout_seconds):
        seen.append((phases, timeout_seconds))
        return False

    monkeypatch.setattr(worker, "run_once", record)
    monkeypatch.setattr(worker, "settings", replace(worker.settings, agent_enabled=True, factory_model_timeout_seconds=600))
    asyncio.run(worker.serve("coordinator", once=True))
    asyncio.run(worker.serve("builder", once=True))
    assert seen == [({"plan", "task"}, 600), ({"verify"}, 180)]
    monkeypatch.setattr(worker, "settings", replace(worker.settings, factory_model_timeout_seconds=3601))
    with pytest.raises(SystemExit, match="1 and 3600"):
        asyncio.run(worker.serve("coordinator", once=True))
