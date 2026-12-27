"""Explicit offline pytest probe for a trusted small checkpoint. See NIVO_CHAT_PILOT.md."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from app import main
from app.api import conversations
from app.db import SessionLocal
from app.models import Message
from app.services import ai, native_model
from backend import medha_brain
from medha_local_llm.nivo_pilot import fixtures, workspace_rows


def test_signed_in_pilot(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # Use the actual application prompt with a fixed UTC clock, including on replay.
    stamp = datetime(2026, 12, 27, tzinfo=timezone.utc)
    monkeypatch.setattr(medha_brain, "datetime", type("Clock", (), {"now": staticmethod(lambda tz: stamp)}))
    path = Path(os.environ["NIVO_PILOT_CHECKPOINT"]).resolve(strict=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = replace(ai.settings, ai_provider="native", ai_base_url="", ai_models=(), ai_model="nivo-dev",
                       native_format="decoder", native_device="cpu", native_checkpoint=str(path),
                       native_max_tokens=48, research_synthesis=False)
    for module in (main, conversations, ai, native_model):
        monkeypatch.setattr(module, "settings", settings)
    monkeypatch.setattr(native_model, "_loaded", None)
    monkeypatch.setattr(native_model, "_identity", None)
    monkeypatch.setattr(native_model, "_metadata", {})
    captured = []
    generate = native_model.generate_native

    def record(messages: list[dict[str, str]], *args, **kwargs) -> tuple[str, int, int, str]:
        captured.append([dict(message) for message in messages])
        return generate(messages, *args, **kwargs)

    monkeypatch.setattr(native_model, "generate_native", record)
    groups = fixtures()[1]
    names = ("starter_rephrased", "equation", "python", "equation_rephrased")
    rows = [row for name in names for row in groups[name][:3]]
    matches = direct = streamed = 0
    torch.set_num_threads(1)
    for index, row in enumerate(rows):
        assert len(row) == 2
        torch.manual_seed(index + 42)
        created = signed_in.post("/api/conversations", json={"title": "Pilot"}).raise_for_status()
        url = f"/api/conversations/{created.json()['id']}/messages"
        response = signed_in.post(url, json={"content": row[0]["content"], "search_mode": "off"})
        response.raise_for_status()
        events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
        assert events and events[-1].get("done") and len(captured) == index + 1
        if captured[-1] != workspace_rows([row], stamp.date())[0][:-1]:
            pytest.fail("Workspace messages diverged from the pilot input.")
        saved = signed_in.get(url).raise_for_status().json()[-1]
        assert saved["model_provider"] == "native"
        deltas = [event["delta"] for event in events if "delta" in event]
        if not saved["content"].strip() or "".join(deltas) != saved["content"]:
            pytest.fail("Empty reply or stream and saved transcript differ.")
        with SessionLocal() as db:
            assert db.get(Message, saved["id"]).model_version == digest
        expected = row[-1]["content"].strip()
        matches += saved["content"].strip() == expected
        streamed += len(deltas) > 1
        torch.manual_seed(index + 42)
        direct += generate(row[:-1], max_tokens=48)[0].strip() == expected
    # A passing integration check does not impose a capability score.
    print(json.dumps({"checkpoint_sha256": digest, "total": len(rows), "workspace_exact": matches,
                      "direct_exact": direct, "multiple_deltas": streamed, "workspace_date": stamp.date().isoformat()}))
