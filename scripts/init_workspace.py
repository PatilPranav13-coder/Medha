"""Create a private local-development configuration without replacing an existing file."""
from __future__ import annotations

import os
from pathlib import Path
import secrets


def initialize(env: Path, profile: str = "") -> int:
    model = [
        "MEDHA_AI_PROVIDER=native",
        "MEDHA_MODEL_NAME=medha-native",
        "MEDHA_NATIVE_CHECKPOINT=",
        "MEDHA_NATIVE_DEVICE=cpu",
    ]
    if profile:
        from backend.app.core.foundation import PROFILES

        if profile not in PROFILES:
            raise ValueError("Unknown foundation profile.")
        model = [
            "MEDHA_AI_PROVIDER=ollama",
            "MEDHA_AI_BASE_URL=http://127.0.0.1:11434",
            "MEDHA_FOUNDATION_PROFILE=" + profile,
            "MEDHA_MODEL_CONTEXT_TOKENS=8192",
            "MEDHA_REQUIRE_CHAT=true",
        ]
    content = "\n".join([
        "# Local development only; never commit this file.",
        "MEDHA_ENV=development",
        "MEDHA_AUTH_SECRET=" + secrets.token_urlsafe(48),
        "MEDHA_COOKIE_SECURE=false",
        "MEDHA_DATABASE_URL=sqlite:///./medha.db",
        "MEDHA_STORAGE_DIR=./data/private-documents",
        "MEDHA_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000",
        *model,
        "MEDHA_EMBEDDING_MODEL=",
        "NEXT_PUBLIC_API_BASE_URL=http://localhost:8000", "",
    ])
    try:
        descriptor = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print("Existing .env preserved. Review its database, model and storage settings.")
        return 0
    with os.fdopen(descriptor, "w") as stream:
        stream.write(content)
    if profile:
        print(f"Created local settings for {profile}. Restart the API to verify the model.")
    else:
        print("Created local settings. No model or outside service was connected.")
    print("Next: python -m alembic -c backend/alembic.ini upgrade head")
    print("Then: python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000")
    print("In another terminal: cd frontend, then npm ci and npm run dev")
    return 0


def main() -> int:
    return initialize(Path(__file__).resolve().parents[1] / ".env")


if __name__ == "__main__":
    raise SystemExit(main())
