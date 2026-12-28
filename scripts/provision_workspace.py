"""Provision purchased or operator-approved seats in the canonical Nivaru database."""
from __future__ import annotations

import argparse

from app.api.workspaces import provision
from app.db import SessionLocal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("laboratory", "enterprise"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--owner-email", required=True)
    parser.add_argument("--seats", required=True, type=int)
    args = parser.parse_args()
    with SessionLocal() as db:
        try:
            workspace = provision(db, args.kind, args.name, args.owner_email, args.seats)
        except ValueError as exc:
            parser.error(str(exc))
        print(workspace.id)


if __name__ == "__main__":
    main()
