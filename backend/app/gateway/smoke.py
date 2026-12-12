"""Explicit owner-run live provider check; never invoked by tests or catalogue reads."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from decimal import Decimal

from app.db import SessionLocal
from app.gateway.service import Gateway
from app.gateway.types import GatewayRequest
from app.models import User, new_id


async def check(profile: str, user_id: str) -> int:
    if not user_id:
        print("Set MEDHA_AGENT_SMOKE_USER_ID to an existing consenting owner's ID or pass --user-id.")
        return 2
    with SessionLocal() as db:
        if db.get(User, user_id) is None:
            print("The configured smoke-test owner does not exist.")
            return 2
        result = await Gateway(db).complete(user_id, new_id(),
            GatewayRequest([{"role": "user", "content": "Reply with the single word READY."}], max_output_tokens=32),
            profile_id=profile, run_token_limit=4096, run_cost_limit=Decimal("0.10"))
        # Do not print response text or credentials; this checks transport, not intelligence.
        print(json.dumps({"profile_id": result["profile_id"], "received_text": bool(result["text"]),
                          "usage": result["usage"], "stop_reason": result["stop_reason"],
                          "error": result.get("error"), "capability_evaluated": False}))
        return 1 if result.get("error") or not result["text"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--user-id", default=os.getenv("MEDHA_AGENT_SMOKE_USER_ID", ""))
    args = parser.parse_args()
    try:
        return asyncio.run(check(args.profile, args.user_id))
    except Exception:
        print("Smoke check could not run. Check migrations, flags, configuration and owner budgets.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
