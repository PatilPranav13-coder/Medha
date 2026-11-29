# Test environment must be configured before importing the application.
# ruff: noqa: E402
from __future__ import annotations

import os
import tempfile
from dataclasses import replace

_test_db_directory = tempfile.TemporaryDirectory(prefix="medha-workspace-tests-")
os.environ["MEDHA_AUTH_SECRET"] = "test-only-secret-for-medha-tests-at-least-32-bytes"
os.environ["MEDHA_DATABASE_URL"] = f"sqlite:///{_test_db_directory.name}/test_medha.db"
os.environ["MEDHA_AI_PROVIDER"] = "ollama"
os.environ["MEDHA_AI_BASE_URL"] = "http://ollama.invalid:11434"
os.environ["MEDHA_MODEL_NAME"] = "test-model"
os.environ["MEDHA_EMBEDDING_MODEL"] = ""

import pytest
from fastapi.testclient import TestClient

from app.db import Base, engine
from app.main import _rate_lock, _rate_windows, app


@pytest.fixture(autouse=True)
def private_test_storage(tmp_path, monkeypatch):
    from app.services import storage

    monkeypatch.setattr(storage, "settings", replace(storage.settings, storage_dir=str(tmp_path / "originals")))


@pytest.fixture
def client():
    with _rate_lock:
        _rate_windows.clear()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def signed_in(client: TestClient) -> TestClient:
    response = client.post("/api/auth/register", json={"email": "dev@example.com", "password": "local-test-password"})
    assert response.status_code == 201
    return client
