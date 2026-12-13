"""Read-only deployment guards; no Docker daemon or YAML dependency required.

These checks deliberately cover the repository's explicit Compose layout. An
anchor, merge or extended configuration must be reviewed before this simple
structural guard can accept it; this is not a general-purpose YAML parser.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _services() -> dict[str, str]:
    source = (ROOT / "docker-compose.yml").read_text()
    assert not re.search(r"(?:^|\s)(?:&|\*)[A-Za-z_]", source), "Review Compose aliases before changing isolation guards."
    assert "<<:" not in source, "Merged Compose settings require an explicit isolation review."
    services = {}
    active = False
    current = None
    for line in source.splitlines():
        if line == "services:":
            active = True
            continue
        if active and line and not line.startswith((" ", "#")):
            break
        if not active or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"  ([a-z][a-z0-9-]*):", line)
        if match:
            current = match[1]
            assert current not in services, "Duplicate service definitions can hide configuration."
            services[current] = ""
        elif current:
            services[current] += line + "\n"
    assert {"backend", "frontend", "agent-worker", "sandbox-worker"} <= services.keys()
    return services


def _field(service: str, name: str) -> str | None:
    match = re.search(rf"^    {re.escape(name)}:[ \t]*(.*)$", service, re.MULTILINE)
    if not match:
        return None
    value = match[1]
    if value:
        return value
    tail = service[match.end():]
    next_field = re.search(r"^    [a-z_]+:", tail, re.MULTILINE)
    return tail[:next_field.start()] if next_field else tail


def test_docker_socket_authority_is_exclusive_to_the_separate_sandbox_worker():
    services = _services()
    for name, service in services.items():
        # Privileged mode, host namespaces, inherited volumes or extension blocks
        # can undermine separation without spelling a Docker socket directly.
        for field in ("privileged", "network_mode", "pid", "ipc", "devices", "volumes_from", "extends"):
            assert _field(service, field) is None, f"Unexpected host authority in {name}: {field}"
        if name != "sandbox-worker":
            assert not re.search(r"docker\.sock|DOCKER_HOST|(?:tcp://[^\s]+:)?237[56]\b", service), name
            assert "backend/sandbox.Dockerfile" not in service
    worker = services["sandbox-worker"]
    volumes = _field(worker, "volumes")
    assert volumes is not None
    mounts = re.findall(r"^      - (.+)$", volumes, re.MULTILINE)
    assert mounts == ["medha_agent_workspaces:/data/agent-workspaces", "/var/run/docker.sock:/var/run/docker.sock"]
    assert _field(worker, "ports") is None


def test_sandbox_worker_does_not_receive_web_environment_or_provider_credentials():
    worker = _services()["sandbox-worker"]
    assert _field(worker, "env_file") is None
    environment = _field(worker, "environment")
    assert environment is not None
    names = set(re.findall(r"^      ([A-Z][A-Z0-9_]*):", environment, re.MULTILINE))
    assert names == {"MEDHA_DATABASE_URL", "MEDHA_AGENT_ENABLED", "MEDHA_SANDBOX_ENABLED", "MEDHA_SANDBOX_STORAGE_DIR",
                     "MEDHA_NODE_WEB_IMAGE_ID", "MEDHA_FACTORY_NODE_WEB_SHA256", "MEDHA_FACTORY_PYTHON_APP_SHA256", "MEDHA_FACTORY_PYTHON_PDF_SHA256",
                     "MEDHA_FACTORY_REPAIR_LIMIT"}
    assert "MEDHA_NODE_WEB_IMAGE_ID: ${MEDHA_NODE_WEB_IMAGE_ID:-}" in environment
    for setting, default in (("NODE_WEB_SHA256", ""), ("PYTHON_APP_SHA256", ""), ("PYTHON_PDF_SHA256", ""), ("REPAIR_LIMIT", "2")):
        key = "MEDHA_FACTORY_" + setting
        assert f"{key}: ${{{key}:-{default}}}" in environment
    assert "MEDHA_AGENT_ENABLED: ${MEDHA_AGENT_ENABLED:-false}" in environment
    assert "MEDHA_SANDBOX_ENABLED: ${MEDHA_SANDBOX_ENABLED:-false}" in environment
    assert not re.search(r"API_KEY|AUTH_SECRET|TOKEN|PASSWORD_FILE", environment)


def test_workers_remain_opt_in_and_have_read_only_roots_and_reduced_privileges():
    services = _services()
    for name in ("agent-worker", "sandbox-worker"):
        service = services[name]
        assert json.loads(_field(service, "profiles")) == ["agent"]
        assert _field(service, "read_only") == "true"
        assert json.loads(_field(service, "cap_drop")) == ["ALL"]
        assert json.loads(_field(service, "security_opt")) == ["no-new-privileges:true"]
        mounts = json.loads(_field(service, "tmpfs"))
        assert len(mounts) == 1 and mounts[0].startswith("/tmp:")
        assert {"noexec", "nosuid"} <= set(mounts[0].split(":", 1)[1].split(","))
        assert "size=16m" in mounts[0]
    assert json.loads(_field(services["agent-worker"], "command")) == ["python", "-m", "app.agent.worker"]


def test_only_sandbox_worker_image_contains_docker_cli_and_it_stays_non_root():
    services = _services()
    assert "dockerfile: Dockerfile" in _field(services["backend"], "build")
    assert "dockerfile: Dockerfile" in _field(services["agent-worker"], "build")
    assert "dockerfile: backend/sandbox.Dockerfile" in _field(services["sandbox-worker"], "build")
    web = (ROOT / "Dockerfile").read_text()
    frontend = (ROOT / "frontend/Dockerfile").read_text()
    worker = (ROOT / "backend/sandbox.Dockerfile").read_text()
    for source in (web, frontend):
        assert not re.search(r"(?:^FROM\s+docker:|/usr/local/bin/docker|docker\.sock)", source, re.MULTILINE)
    assert re.search(r"^FROM docker:\d+\.\d+\.\d+-cli AS docker_client$", worker, re.MULTILINE)
    assert "COPY --from=docker_client /usr/local/bin/docker /usr/local/bin/docker" in worker
    assert re.findall(r"^USER (.+)$", worker, re.MULTILINE)[-1] == "10001:10001"
    assert 'CMD ["python", "-m", "app.sandbox.worker"]' in worker
    assert not re.search(r"^EXPOSE\s|COPY\s+\.env\b", worker, re.MULTILINE)


def test_required_docker_ci_gate_refuses_missing_either_image_or_daemon(monkeypatch):
    from . import test_sandbox_docker as gates

    monkeypatch.setenv("MEDHA_REQUIRE_AGENT_DOCKER_TESTS", "1")
    for python_ready, node_ready in ((False, False), (False, True), (True, False)):
        monkeypatch.setattr(gates, "PYTHON_READY", python_ready)
        monkeypatch.setattr(gates, "NODE_READY", node_ready)
        monkeypatch.setattr(gates, "PYTHON_REASON", "Python gate unavailable")
        monkeypatch.setattr(gates, "NODE_REASON", "Node gate unavailable")
        with pytest.raises(RuntimeError, match="forbids skipped Docker gates"):
            gates._enforce_required_docker_tests()
    monkeypatch.setattr(gates, "PYTHON_READY", True)
    monkeypatch.setattr(gates, "NODE_READY", True)
    gates._enforce_required_docker_tests()
    monkeypatch.delenv("MEDHA_REQUIRE_AGENT_DOCKER_TESTS")
    monkeypatch.setattr(gates, "PYTHON_READY", False)
    monkeypatch.setattr(gates, "NODE_READY", False)
    gates._enforce_required_docker_tests()
