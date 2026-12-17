"""Prepare a pinned Medha foundation profile using the existing Ollama service."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from backend.app.core.foundation import PROFILES


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", choices=PROFILES)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--init-local", action="store_true", help="Initialize a new local workspace after pulling")
    mode.add_argument("--compose", action="store_true", help="Use the repository's Ollama container")
    args = cli.parse_args()
    model = PROFILES[args.profile]
    prefix = ["docker", "compose", "exec", "-T", "ollama"] if args.compose else []
    subprocess.run([*prefix, "ollama", "pull", model.model], check=True)
    print(f"Pulled {model.model}. Expected manifest SHA-256 {model.digest}")
    if args.init_local:
        from scripts.init_workspace import initialize

        initialize(Path(__file__).resolve().parents[1] / ".env", args.profile)
    print(f"Use MEDHA_FOUNDATION_PROFILE={args.profile} to require this digest at startup and before chat.")


if __name__ == "__main__":
    main()
