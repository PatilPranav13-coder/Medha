"""Reviewed agent tools; arbitrary execution is always queued to the sandbox.

Local tools bind their scope to the current owned run. Scholarly discovery uses
the existing normalizers behind a bounded, fixed-endpoint HTTP transport. Memory
creation and its retry receipt commit together under the parent run's fence.
"""
from __future__ import annotations

import copy
import os
from datetime import timezone
from uuid import NAMESPACE_URL, uuid5

import httpx
from sqlalchemy import func, select, update

from app.agent.context_store import get_content
from app.agent.context_tools import FETCH_SCHEMA
from app.agent.models import AgentStep
from app.agent.queue import Claim, LostLease, fenced_run
from app.agent.retrieval import load_pinned_context, retrieve_run_evidence
from app.agent.runtime import ToolError
from app.agent.service import clean, content_hash, owned_run
from app.agent.tools.registry import ToolRegistry, ToolSpec
from app.core.config import settings
from app.db import SessionLocal
from app.models import Document, DocumentChunk, Memory, Project, User
from app.sandbox.client import SandboxClient
from app.sandbox.jobs import validate_specification
from app.sandbox.runtime import SANDBOX_TOOLS, sandbox_spec
from app.services import papers
from app.workflows import tools as computations

VERSION = "1.0.0"
MAX_OWNER_MEMORIES = 256
MAX_PAPER_RESPONSE_BYTES = 1024 * 1024
PAPER_ENDPOINTS = frozenset({"https://api.crossref.org/works", "https://api.openalex.org/works",
                             "https://api.semanticscholar.org/graph/v1/paper/search"})
MEMORY_RECEIPT = "builtin_memory_receipt"


def _object(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required, "additionalProperties": False}


def _text(maximum, minimum=0):
    return {"type": "string", "minLength": minimum, "maxLength": maximum}


def _array(items, maximum):
    return {"type": "array", "items": items, "maxItems": maximum}


ID = _text(36, 1)
NULLABLE_ID = {"anyOf": [ID, {"type": "null"}]}
HASH = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
NULLABLE_HASH = {"anyOf": [HASH, {"type": "null"}]}
NONNEGATIVE = {"type": "integer", "minimum": 0}
NUMBER = {"type": "number"}
NULLABLE_NUMBER = {"type": ["number", "null"]}
BOOLEAN = {"type": "boolean"}
ERROR = _object({"error": _object({"code": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,63}$"}})})
MEMORY = _object({"id": ID, "project_id": NULLABLE_ID, "label": _text(120, 1), "content": _text(4000, 1)})
FILE_METADATA = _object({"path": _text(1024, 1), "bytes": NONNEGATIVE, "sha256": HASH})


def _owned(db, run, *, writing=False):
    try:
        current = owned_run(db, run.user_id, run.id)
        if current.state != "running" or current.lease_token != run.lease_token or not run.lease_token:
            raise ValueError("inactive_run")
        if writing:
            current = fenced_run(db, Claim(run.id, run.lease_token))
        if current.project_id is not None and db.scalar(select(Project.id).where(
                Project.id == current.project_id, Project.user_id == current.user_id)) is None:
            raise ValueError("not_found")
        return current
    except (ValueError, LostLease):
        raise ToolError("permission_denied") from None


def _safe_arguments(db, arguments):
    if clean(db, arguments) != arguments:
        raise ToolError("invalid_arguments")


def _search_arguments(arguments, *, default_limit, maximum_limit, required=False):
    query = arguments.get("query", "")
    limit = arguments.get("limit", default_limit)
    if (not isinstance(query, str) or len(query) > 300 or required and not query.strip()
            or type(limit) is not int or not 1 <= limit <= maximum_limit):
        raise ValueError("invalid_arguments")
    return {"query": query.strip(), "limit": limit}


def _memory_arguments(arguments):
    label, content = arguments.get("label"), arguments.get("content")
    if (not isinstance(label, str) or not 1 <= len(label.strip()) <= 120
            or not isinstance(content, str) or not content.strip() or len(content) > 4000
            or arguments.get("scope", "project") not in {"project", "global"}):
        raise ValueError("invalid_arguments")
    result = {"label": label.strip(), "content": content}
    if "scope" in arguments:
        result["scope"] = arguments["scope"]
    return result


def _search_schema(default_limit, maximum_limit, *, required=False):
    return _object({"query": _text(300, 1 if required else 0),
                    "limit": {"type": "integer", "minimum": 1, "maximum": maximum_limit,
                              "default": default_limit}}, ["query"] if required else [])


PROJECT_RESULT = _object({"project_id": NULLABLE_ID, "query": _text(300), "truncated": BOOLEAN,
    "documents": _array(_object({"document_id": ID, "filename": _text(255, 1), "extension": _text(16),
        "size_bytes": NONNEGATIVE, "source_sha256": NULLABLE_HASH, "source_url": _text(2000),
        "license_label": _text(160), "chunk_count": NONNEGATIVE}), 20)})
PASSAGE = _object({"document_id": ID, "filename": _text(255, 1), "page": {"type": ["integer", "null"], "minimum": 1},
    "chunk": {"type": "integer", "minimum": 1}, "passage": _text(12000), "score": {"type": "number", "minimum": 0},
    "passage_id": ID, "source_sha256": NULLABLE_HASH, "passage_sha256": HASH, "source_url": _text(2000),
    "license_label": _text(160), "retrieved_at": {"type": ["string", "null"], "maxLength": 64},
    "citation_path": _text(256, 1)})
EVIDENCE_RESULT = _object({"query": _text(300), "method": {"const": "local_bm25"},
    "fallback_reason": {"type": "null"}, "passages": _array(PASSAGE, 12),
    "indexed_passages": {"type": "integer", "minimum": 0, "maximum": 5000},
    "semantic_passages": {"type": "integer", "minimum": 0, "maximum": 5000}, "embedding_model": {"type": "null"}})


class BoundedPaperClient:
    """Only these reviewed endpoints can be requested through paper discovery.

    Identity encoding avoids an unbounded decompression step before enforcing the
    decoded-body cap. Redirect responses are rejected before reading their body.
    """

    def __init__(self, client):
        self.client = client

    async def get(self, url, *, params=None, headers=None):
        if url not in PAPER_ENDPOINTS:
            raise ValueError("paper_endpoint_forbidden")
        request_headers = {**(headers or {}), "Accept-Encoding": "identity"}
        async with self.client.stream("GET", url, params=params, headers=request_headers,
                                      follow_redirects=False) as response:
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity").lower().strip() not in {"", "identity"}:
                raise ValueError("paper_encoding_forbidden")
            advertised = response.headers.get("content-length")
            if advertised is not None and (not advertised.isdigit() or int(advertised) > MAX_PAPER_RESPONSE_BYTES):
                raise ValueError("paper_response_limit")
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if len(body) + len(chunk) > MAX_PAPER_RESPONSE_BYTES:
                    raise ValueError("paper_response_limit")
                body.extend(chunk)
            return httpx.Response(response.status_code, content=bytes(body), request=response.request,
                                  headers={"Content-Type": "application/json"})


def _paper_result_schema():
    schema = papers.SearchResult.model_json_schema()
    schema["additionalProperties"] = False
    schema["properties"]["papers"]["maxItems"] = 12
    schema["properties"]["providers"]["maxProperties"] = 3
    schema["properties"]["query"] = _text(300, 1)
    schema["properties"]["content_level"] = {"const": "metadata_only"}
    schema["required"] = [*schema["required"], "query", "content_level"]
    for definition in schema.get("$defs", {}).values():
        if "properties" in definition:
            definition["additionalProperties"] = False
    schema["$defs"]["Paper"]["properties"]["authors"]["items"] = _text(150)
    return schema


def _computation_schema(name):
    common = {"tool_id": {"const": name}, "tool_version": {"const": computations.VERSION},
        "tool_source_sha256": HASH, "evidence_level": {"const": computations.evidence_level(name)},
        "method": _text(2000, 1), "warnings": _array(_text(2000), 20),
        "verification": _object({"passed": BOOLEAN, "checks": _array(_text(2000), 20)}),
        "references": _array(_object({"title": _text(500), "url": _text(2000)}), 10)}
    counts = {"count": {"type": "integer", "minimum": 1}, "missing_rows": NONNEGATIVE, "total_rows": NONNEGATIVE}
    if name == "csv_summary":
        common["metrics"] = _object({**counts, "mean": NUMBER, "median": NUMBER, "minimum": NUMBER,
            "maximum": NUMBER, "sample_standard_deviation": NULLABLE_NUMBER, "standard_error": NULLABLE_NUMBER})
        common["mean_interval_95"] = {"anyOf": [
            {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2}, {"type": "null"}]}
    elif name == "linear_regression":
        common["metrics"] = _object({**counts, "slope": NUMBER, "intercept": NUMBER, "r_squared": NULLABLE_NUMBER,
                                     "residual_rmse": NUMBER, "residual_standard_error": NUMBER})
        common["series"] = _array(_object({"x": NUMBER, "y": NUMBER, "fitted": NUMBER}), 200)
        common["series_truncated"] = BOOLEAN
    elif name == "brayton_sweep":
        common["metrics"] = _object({"minimum_efficiency": NUMBER, "maximum_efficiency": NUMBER,
                                     "points": {"type": "integer", "minimum": 2, "maximum": 200}})
        common["series"] = _array(_object({"pressure_ratio": NUMBER, "efficiency": NUMBER}), 200)
    else:
        common["metrics"] = _object({key: NUMBER for key in (
            "final_value", "analytic_final_value", "maximum_absolute_error", "step_size", "verification_tolerance")})
        common["series"] = _array(_object({"time": NUMBER, "value": NUMBER,
                                           "reference": NUMBER, "absolute_error": NUMBER}), 202)
    return _object(common)


def _sandbox_arguments(name):
    schema = copy.deepcopy(SANDBOX_TOOLS[name][2])
    if "path" in schema["properties"]:
        schema["properties"]["path"] = _text(240, 1)
    if "limits" in schema["properties"]:
        schema["properties"]["limits"] = _object({
            "timeout_seconds": {"type": "number", "minimum": 0.1, "maximum": 120},
            "memory_mb": {"type": "integer", "minimum": 64, "maximum": 1024},
            "cpus": {"type": "number", "minimum": 0.1, "maximum": 2},
            "pids": {"type": "integer", "minimum": 8, "maximum": 128},
            "max_output_bytes": {"type": "integer", "minimum": 1024, "maximum": 65536},
            "workspace_bytes": {"type": "integer", "minimum": 1024, "maximum": 8 * 1024 * 1024},
            "max_files": {"type": "integer", "minimum": 1, "maximum": 128},
            "max_file_bytes": {"type": "integer", "minimum": 1, "maximum": 1024 * 1024},
        }, [])
        schema["properties"]["command"]["maxItems"] = 20
    return schema


def _sandbox_result(name):
    revision = {"workspace_revision": NULLABLE_HASH}
    if name == "workspace_read":
        success = _object({**revision, "path": _text(240, 1), "content": _text(16384), "sha256": HASH,
            "offset": NONNEGATIVE, "next_offset": NONNEGATIVE, "total_characters": NONNEGATIVE, "truncated": BOOLEAN})
    elif name == "workspace_write":
        success = _object({**revision, "path": _text(240, 1), "bytes": NONNEGATIVE, "sha256": HASH})
    elif name == "workspace_list":
        success = _object({**revision, "files": _array(FILE_METADATA, 128)})
    else:
        resources = _object({"measurement": {"enum": ["unavailable", "sampled_docker_stats_not_exact_peaks"]},
            "peak_memory_bytes": {"type": ["integer", "null"], "minimum": 0},
            "peak_pids": {"type": ["integer", "null"], "minimum": 0}, "samples": NONNEGATIVE,
            "oom_killed": {"type": ["boolean", "null"]}, "memory_limit_bytes": NONNEGATIVE,
            "cpu_limit": {"type": "number", "minimum": 0}, "pids_limit": NONNEGATIVE,
            "workspace_limit_bytes": NONNEGATIVE}, [])
        success = _object({**revision, "exit_code": {"type": "integer"}, "stdout": _text(65536),
            "stderr": _text(65536), "changed_files": _array(FILE_METADATA, 128),
            "deleted_files": _array(_text(1024, 1), 128), "duration_seconds": {"type": "number", "minimum": 0},
            "resource_use": resources, "error_code": {"type": ["string", "null"], "maxLength": 64},
            "stdout_truncated": BOOLEAN, "stderr_truncated": BOOLEAN})
        counts = {key: {"type": "integer", "minimum": 0, "maximum": 100000} for key in (
            "total", "passed", "failed", "errors", "skipped", "expected_failures", "unexpected_successes", "cancelled", "todo")}
        status = {"enum": ["pass", "fail", "inconclusive"]}
        checks = _object({"protocol": {"const": "medha_checks_v1"}, "mode": {"enum": ["tests", "review"]},
            "language": {"enum": ["python", "node"]}, "tests": _object({"status": status, **counts}),
            "lint": _object({"status": status, "tool": {"enum": ["ruff", "node_check", "not_requested"]},
                "version": {"type": ["string", "null"], "maxLength": 64},
                "checked_files": {"type": "integer", "minimum": 0, "maximum": 128},
                "exit_code": {"type": ["integer", "null"], "minimum": -255, "maximum": 255}}),
            "limitations": _array(_text(400, 1), 8),
            "binding": _object({"input_sha256": HASH, "output_sha256": HASH, "command_sha256": HASH, "image": _text(200, 1)})})
        # Older ordinary execution records may lack this field. A verifier
        # requires a non-null structured check and its owned job binding.
        success["properties"]["checks"] = {"anyOf": [{"type": "null"}, checks]}
    return {"oneOf": [success, ERROR]}


def build_builtin_specs(session_factory=SessionLocal, sandbox_client=None, paper_client_factory=None) -> list[ToolSpec]:
    sandbox = sandbox_client or SandboxClient(session_factory)
    client_factory = paper_client_factory or httpx.AsyncClient

    async def project_search(run, arguments, _action_id):
        with session_factory() as db:
            current = _owned(db, run)
            query, limit = arguments.get("query", ""), arguments.get("limit", 10)
            documents = []
            if current.project_id is not None:
                statement = select(Document).where(Document.user_id == current.user_id,
                    Document.project_id == current.project_id).order_by(Document.filename, Document.id).limit(limit + 1)
                if query:
                    statement = statement.where(Document.filename.icontains(query, autoescape=True))
                documents = list(db.scalars(statement))
            counts = dict(db.execute(select(DocumentChunk.document_id, func.count()).where(
                DocumentChunk.document_id.in_([item.id for item in documents[:limit]]),
                DocumentChunk.user_id == current.user_id, DocumentChunk.project_id == current.project_id,
            ).group_by(DocumentChunk.document_id)).all()) if documents else {}
            return {"project_id": current.project_id, "query": query, "truncated": len(documents) > limit,
                "documents": [{"document_id": item.id, "filename": item.filename, "extension": item.extension,
                    "size_bytes": item.size_bytes, "source_sha256": item.sha256, "source_url": item.source_url,
                    "license_label": item.license_label, "chunk_count": counts.get(item.id, 0)}
                    for item in documents[:limit]]}

    async def evidence_search(run, arguments, _action_id):
        with session_factory() as db:
            current = _owned(db, run)
            return await retrieve_run_evidence(db, current.user_id, current.project_id,
                                              arguments["query"], limit=arguments.get("limit", 6), use_semantic=False)

    async def memory_read(run, arguments, _action_id):
        with session_factory() as db:
            current = _owned(db, run)
            pinned = load_pinned_context(db, current.user_id, current.project_id, arguments.get("query", ""))
            return {"memories": pinned["memories"][:arguments.get("limit", 4)]}

    async def memory_write(run, arguments, action_id):
        try:
            arguments = _memory_arguments(arguments)
        except (ValueError, TypeError):
            raise ToolError("invalid_arguments") from None
        with session_factory() as db:
            current = _owned(db, run, writing=True)
            _safe_arguments(db, arguments)
            scope = arguments.get("scope", "project" if current.project_id else "global")
            if scope == "project" and current.project_id is None:
                raise ToolError("invalid_arguments")
            project_id = current.project_id if scope == "project" else None
            step = db.get(AgentStep, action_id)
            if (not step or step.run_id != current.id or step.type != "tool_call" or step.status != "started"
                    or not step.data.get("execution_started")
                    or step.data.get("action", {}).get("name") != "memory_write"):
                raise ToolError("permission_denied")
            digest = content_hash({"user_id": current.user_id, "run_id": current.id,
                                   "project_id": project_id, "arguments": arguments})
            receipt = step.data.get(MEMORY_RECEIPT)
            if receipt is not None:
                if not isinstance(receipt, dict) or receipt.get("arguments_hash") != digest:
                    raise ToolError("invalid_arguments")
                db.commit()
                return receipt["result"]
            # Different runs belonging to one owner can write simultaneously.
            # Serialize the owner-wide quota as well as this run's action receipt.
            locked = db.execute(update(User).where(User.id == current.user_id).values(id=User.id),
                                execution_options={"synchronize_session": False})
            if locked.rowcount != 1:
                raise ToolError("permission_denied")
            memory_id = str(uuid5(NAMESPACE_URL, f"medha:agent-memory:{current.user_id}:{current.id}:{action_id}"))
            memory = db.get(Memory, memory_id)
            if memory is not None:
                if (memory.user_id, memory.project_id, memory.label, memory.content) != (
                        current.user_id, project_id, arguments["label"], arguments["content"]):
                    raise ToolError("invalid_arguments")
            else:
                count = db.scalar(select(func.count()).select_from(Memory).where(Memory.user_id == current.user_id))
                if count >= MAX_OWNER_MEMORIES:
                    raise ToolError("tool_unavailable")
                memory = Memory(id=memory_id, user_id=current.user_id, project_id=project_id,
                                label=arguments["label"], content=arguments["content"])
                db.add(memory)
                db.flush()
            created = memory.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            result = {"memory": {"id": memory.id, "project_id": memory.project_id,
                                 "label": memory.label, "content": memory.content},
                      "operation": "created", "created_at": created.isoformat()}
            step.data = {**step.data, MEMORY_RECEIPT: {"arguments_hash": digest, "result": result}}
            db.commit()
            return result

    async def paper_search(run, arguments, _action_id):
        with session_factory() as db:
            _owned(db, run)
            _safe_arguments(db, arguments)
        try:
            async with client_factory(timeout=httpx.Timeout(10.0), follow_redirects=False, trust_env=False,
                    limits=httpx.Limits(max_connections=3, max_keepalive_connections=0),
                    headers={"Accept": "application/json", "Accept-Encoding": "identity"}) as client:
                result = await papers.discover(BoundedPaperClient(client), arguments["query"],
                    arguments.get("limit", 6), openalex=settings.openalex_enabled,
                    openalex_key=os.getenv("MEDHA_OPENALEX_API_KEY", ""),
                    semantic_key=os.getenv("MEDHA_SEMANTIC_SCHOLAR_API_KEY", ""))
            return {**result.model_dump(mode="json"), "query": arguments["query"], "content_level": "metadata_only"}
        except Exception:
            raise ToolError("tool_unavailable") from None

    async def context_fetch(run, arguments, _action_id):
        with session_factory() as db:
            current = _owned(db, run)
            try:
                return get_content(db, current.user_id, current.id, arguments["sha256"],
                                   offset=arguments.get("offset", 0), length=arguments.get("length", 8192))
            except ValueError:
                raise ToolError("invalid_arguments") from None

    def spec(name, description, arguments, result, handler, *, risk="read", permission="project:read",
             timeout=10, normalize=None, available=None):
        return ToolSpec(name, description, arguments, result, risk, permission, timeout, True, VERSION,
                        handler, normalize, available)

    result = [
        spec("project_search", "Search document filenames and metadata in this run's owned project.",
             _search_schema(10, 20), PROJECT_RESULT, project_search,
             normalize=lambda args: _search_arguments(args, default_limit=10, maximum_limit=20)),
        spec("evidence_search", "Search stored project passages locally with provenance; no embedding provider call.",
             _search_schema(6, 12, required=True), EVIDENCE_RESULT, evidence_search,
             normalize=lambda args: _search_arguments(args, default_limit=6, maximum_limit=12, required=True)),
        spec("memory_read", "Read relevant owner memories from this project and global preferences.",
             _search_schema(4, 4), _object({"memories": _array(MEMORY, 4)}), memory_read, permission="memory:read",
             normalize=lambda args: _search_arguments(args, default_limit=4, maximum_limit=4)),
        spec("memory_write", "Create an owner memory once; cannot edit project instructions or existing memories.",
             _object({"label": _text(120, 1), "content": _text(4000, 1), "scope": {"enum": ["project", "global"]}},
                     ["label", "content"]),
             _object({"memory": MEMORY, "operation": {"const": "created"}, "created_at": _text(64, 1)}),
             memory_write, permission="memory:write", risk="write", normalize=_memory_arguments),
        spec("paper_search", "Discover scholarly metadata from fixed providers; full papers are not read.",
             _search_schema(6, 12, required=True), _paper_result_schema(), paper_search,
             permission="papers:search", risk="network", timeout=25,
             normalize=lambda args: _search_arguments(args, default_limit=6, maximum_limit=12, required=True)),
        spec("context_fetch", "Fetch a bounded range of this run's stored content by SHA-256.", FETCH_SCHEMA,
             _object({"text": _text(8192), "offset": NONNEGATIVE, "total_characters": NONNEGATIVE,
                "next_offset": NONNEGATIVE, "sha256": HASH, "tainted": BOOLEAN, "truncated": BOOLEAN}),
             context_fetch, permission="context:read"),
    ]
    for name in computations.SCHEMAS:
        def normalize(arguments, tool=name):
            return computations.normalise_inputs(tool, arguments)

        async def compute(run, arguments, _action_id, tool=name):
            with session_factory() as db:
                _owned(db, run)
            try:
                return {**computations.execute(tool, arguments), "tool_id": tool,
                        "tool_version": computations.VERSION, "tool_source_sha256": computations.source_hash(),
                        "evidence_level": computations.evidence_level(tool)}
            except (ValueError, ArithmeticError):
                raise ToolError("invalid_arguments") from None

        metadata = next(item for item in computations.CATALOG if item["id"] == name)
        result.append(spec(name, metadata["description"], computations.SCHEMAS[name].model_json_schema(),
                           _computation_schema(name), compute, permission="compute:run", normalize=normalize))
    for name, (description, risk, _schema) in SANDBOX_TOOLS.items():
        def normalize(arguments, tool=name):
            operation, specification = sandbox_spec(tool, arguments)
            validate_specification(operation, specification)
            return arguments

        async def sandbox_tool(run, arguments, action_id, tool=name):
            with session_factory() as db:
                _owned(db, run)
                _safe_arguments(db, arguments)
            operation, specification = sandbox_spec(tool, arguments)
            validate_specification(operation, specification)
            return await sandbox.execute(run, action_id, operation, specification)

        permission = "workspace:read" if risk == "read" else "workspace:write" if risk == "write" else "sandbox:execute"
        result.append(spec(name, description, _sandbox_arguments(name), _sandbox_result(name), sandbox_tool,
                           risk=risk, permission=permission, timeout=180, normalize=normalize,
                           available=lambda: settings.sandbox_enabled))
    return result


def make_builtin_registry(session_factory=SessionLocal, sandbox_client=None, paper_client_factory=None) -> ToolRegistry:
    return ToolRegistry(build_builtin_specs(session_factory, sandbox_client, paper_client_factory))
