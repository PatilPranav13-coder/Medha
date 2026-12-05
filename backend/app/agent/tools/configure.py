"""Operator-only replacement of an owner's tool grants; no external requests."""
from __future__ import annotations

import argparse
import json

from app.agent.tools.policy import SAFE_PERMISSIONS, SAFE_TOOL_NAMES, configure_allowance, owner_policy
from app.db import SessionLocal


def main(argv=None, *, session_factory=SessionLocal, registry=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--tool", action="append", default=[], help="Granted tool name; repeat to replace the complete grant.")
    parser.add_argument("--permission", action="append", default=[], help="Granted permission; repeat as needed.")
    parser.add_argument("--include-safe-defaults", action="store_true", help="Include the eight default local tools and their permissions.")
    parser.add_argument("--deny-all", action="store_true", help="Persist an explicit empty grant.")
    parser.add_argument("--show", action="store_true", help="Show effective metadata without changing any grant.")
    args = parser.parse_args(argv)
    changing = bool(args.tool or args.permission or args.include_safe_defaults or args.deny_all)
    if args.show and changing or args.deny_all and (args.tool or args.permission or args.include_safe_defaults):
        parser.error("Choose one grant operation or --show.")
    if not args.show and not changing:
        parser.error("Specify the complete grant, --include-safe-defaults, --deny-all, or --show.")
    try:
        if registry is None and not args.show:
            from app.agent.tools.builtins import make_builtin_registry
            registry = make_builtin_registry(session_factory)
        with session_factory() as db:
            if not args.show:
                names = set(args.tool) | (set(SAFE_TOOL_NAMES) if args.include_safe_defaults else set())
                permissions = set(args.permission) | (set(SAFE_PERMISSIONS) if args.include_safe_defaults else set())
                if any(registry.get(name) is None for name in names):
                    raise ValueError("unknown_tool")
                known_permissions = {spec.permission for spec in registry}
                if not permissions <= known_permissions:
                    raise ValueError("unknown_permission")
                configure_allowance(db, args.user_id, names, permissions)
                db.commit()
            policy = owner_policy(db, args.user_id)
            print(json.dumps({"user_id": policy.user_id, "tool_names": sorted(policy.tool_names),
                              "permissions": sorted(policy.permissions), "revision": policy.revision}, sort_keys=True))
    except Exception:
        print("Tool grants were not changed. Check the owner, registered names, permissions, and migrations.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
