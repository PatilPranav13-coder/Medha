"""Run coordinators and trusted builders as separately permissioned services."""
import argparse
import asyncio
from contextlib import suppress
import logging

from sqlalchemy.exc import OperationalError

from app.core.config import settings
from app.db import SessionLocal
from app.factory.engine import run_once
from app.factory.planning import plan
from app.factory.specialists import execute
from app.factory.verification import verify
from app.factory.telemetry import heartbeat_loop


async def serve(role: str, once: bool = False) -> None:
    if not settings.agent_enabled:
        raise SystemExit("Enable MEDHA_AGENT_ENABLED before starting a factory worker.")
    phases = {"verify"} if role == "builder" else {"plan", "task"}
    timeout = settings.factory_model_timeout_seconds if role == "coordinator" else 180
    if not 1 <= timeout <= 3600:
        raise SystemExit("MEDHA_FACTORY_MODEL_TIMEOUT_SECONDS must be between 1 and 3600.")
    health = asyncio.create_task(heartbeat_loop(role, SessionLocal))
    try:
        while True:
            try:
                active = await run_once(SessionLocal, plan, execute, verify, phases=phases, timeout_seconds=timeout)
            except OperationalError:
                if once:
                    raise
                # Connection recovery must not expose SQL parameters or generated files in logs.
                logging.getLogger("medha.factory").warning("Database unavailable; retrying the factory queue.")
                await asyncio.sleep(2)
                continue
            if once:
                return
            if not active:
                await asyncio.sleep(0.5)
    finally:
        health.cancel()
        with suppress(asyncio.CancelledError):
            await health


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("coordinator", "builder"), required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    asyncio.run(serve(args.role, args.once))
