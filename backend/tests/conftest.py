# Test environment must be configured before importing the application.
# ruff: noqa: E402
from __future__ import annotations

import os
import tempfile
from dataclasses import replace

_test_db_directory = tempfile.TemporaryDirectory(prefix="medha-workspace-tests-")
os.environ["MEDHA_AUTH_SECRET"] = "test-only-secret-for-medha-tests-at-least-32-bytes"
os.environ["MEDHA_DATABASE_URL"] = f"sqlite:///{_test_db_directory.name}/test_medha.db"
if os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("MEDHA_CI_WORKSPACE_POSTGRES") == "1":
    # Only the disposable database created by the CI service can enter the destructive test fixture.
    os.environ["MEDHA_DATABASE_URL"] = "postgresql+psycopg2://medha_ci:local-ci-only@127.0.0.1:5432/medha_accounts_ci"
os.environ["MEDHA_FOUNDATION_PROFILE"] = ""
os.environ["MEDHA_AI_PROVIDER"] = "ollama"
os.environ["MEDHA_AI_BASE_URL"] = "http://ollama.invalid:11434"
os.environ["MEDHA_AI_API_KEY"] = ""
os.environ["MEDHA_MODELS"] = ""
os.environ["MEDHA_REQUIRE_CHAT"] = "false"
os.environ["MEDHA_RESEARCH_SYNTHESIS"] = "false"
os.environ["MEDHA_MODEL_NAME"] = "test-model"
os.environ["MEDHA_EMBEDDING_MODEL"] = ""

import pytest
from . import signup_details
from fastapi.testclient import TestClient

from app.db import Base, engine
from app.main import app, settings, workspace_rate_limits


def pytest_sessionfinish(session, exitstatus):
    # Release pooled SQLite file handles before TemporaryDirectory cleanup on Windows.
    engine.dispose()


@pytest.fixture(autouse=True)
def private_test_storage(tmp_path, monkeypatch):
    from app.services import storage

    monkeypatch.setattr(storage, "settings", replace(storage.settings, storage_dir=str(tmp_path / "originals")))


@pytest.fixture
def client():
    app.state.rate_limits = workspace_rate_limits(settings)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def signed_in(client: TestClient) -> TestClient:
    response = client.post("/api/auth/register", json=signup_details("dev@example.com", "local-test-password"))
    assert response.status_code == 201
    return client
