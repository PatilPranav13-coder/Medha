"""Load reviewed profile configuration without contacting a provider."""
from __future__ import annotations

import argparse
from pathlib import Path

from app.db import SessionLocal
from app.gateway.profiles import seed_profiles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        with SessionLocal() as db:
            count = seed_profiles(db, args.config)
    except Exception:
        print("Profile configuration was not loaded. Check its schema and apply migrations.")
        return 1
    print(f"Loaded {count} operator-managed profiles. No provider request was made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
