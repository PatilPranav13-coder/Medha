"""Bounded data-pool orchestration. All external effects start at the CLI."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

from .pool_candidates import generate
from .pool_heldout import generate_heldout
from .pool_sources import CONFIG, ROOT, acquire, admission, canonical, catalog, digest


def settings(path: Path) -> dict:
    config = json.loads(path.read_bytes())
    for key, ceiling in (
        ("max_records", 1000),
        ("page_bytes", 2_000_000),
        ("total_input_bytes", 16_000_000),
        ("output_bytes", 32_000_000),
        ("seconds", 300),
    ):
        if type(config[key]) is not int or not 0 < config[key] <= ceiling:
            raise ValueError(f"invalid budget {key}")
    if type(config["candidates"]) is not int or not 0 <= config["candidates"] <= config["max_records"] - len(
        config["sources"]
    ):
        raise ValueError("invalid candidate budget")
    if not 0 <= config["synthetic_max_fraction"] <= 0.15:
        raise ValueError("synthetic ceiling")
    if len({s["sha256"] for s in config["sources"]}) != len(config["sources"]):
        raise ValueError("duplicate source selection")
    return config


def audit(config: dict) -> dict:
    path = ROOT / "datasets/medha_dataset_starter_pack/config"
    status = {r["key"]: r["status"] for r in json.loads((path / "datasets.json").read_bytes())["datasets"]}
    status.update(
        {
            r["source_id"]: r["usage_status"]
            for r in json.loads((path / "software_engineering_sources.json").read_bytes())["sources"]
        }
    )
    status.update({k: v["rights_status"] for k, v in catalog().items()})
    planned = []
    blocked = []
    for src in config["sources"]:
        try:
            admission(src, catalog())
            planned.append(src["url"])
        except (ValueError, PermissionError, KeyError):
            blocked.append({"source": src.get("book"), "reason": "unapproved_or_unreviewed_selection"})
    return dict(
        source_status=status,
        blocked=blocked,
        planned_pages=planned,
        max_input_bytes=config["total_input_bytes"],
        candidate_count=config["candidates"],
    )


def atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def jsonlines(path: Path, rows) -> None:
    atomic(path, b"".join(canonical(x) + b"\n" for x in rows))


def run(
    root: Path, config_path: Path, mode: str, dry: bool, verify_code: bool = False, prime_code: str | None = None
) -> dict:
    config = settings(config_path)
    if mode not in {"approved", "offline"}:
        raise ValueError("unknown pool mode")
    config = dict(config, verify_code=verify_code or bool(prime_code))
    root = root.expanduser().resolve()
    if root.is_relative_to(ROOT) or not str(root).strip():
        raise ValueError("select a data root outside the checkout")
    if dry:
        return dict(
            audit(config),
            mode=mode,
            root=str(root),
            will_download=mode == "approved",
            per_page_bytes=config["page_bytes"],
            max_output_bytes=config["output_bytes"],
            seconds=config["seconds"],
            outputs=["decisions.jsonl", "release.json", "exports/", "sealed/"],
        )
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return build(root, config, mode, prime_code)


def build(root: Path, config: dict, mode: str, prime_code: str | None = None) -> dict:
    from .pool_release import finish, verify_release
    from .pool_checks import replay, verify_binding
    from .pool_exclusion import decisions, protected
    from .core import SCHEMA_ROOT
    from .pool_sources import CATALOG

    paths = [
        *Path(__file__).parent.glob("*.py"),
        *SCHEMA_ROOT.glob("*.json"),
        *CONFIG.parent.glob("*.json"),
        CATALOG,
        ROOT / config["curriculum"],
        ROOT / config["mixture"],
        ROOT / "evals/capability/sandbox.py",
        ROOT / "medha_local_llm/prepare_1b.py",
        ROOT / "medha_local_llm/tokenizer.py",
    ]
    pipeline = digest(canonical({str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(paths)}))
    bank, scope = protected()
    signature = digest(canonical([config, pipeline, mode, scope, catalog(), audit(config)]))
    receipt_dir = root / ".checkpoints" / signature / "code"
    deadline = time.monotonic() + config["seconds"]
    originals = [*generate(config), *generate_heldout(config)]
    if prime_code:
        blocked = decisions(originals, bank)
        receipts = []
        for item in originals:
            if item["record_id"] in blocked or item["parameters"].get("language") != prime_code:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError("worker budget expired")
            evidence = replay(
                item, config["verification_images"], max(1, min(10, int((deadline - time.monotonic()) / 3)))
            )
            verify_binding(item, evidence, config["verification_images"])
            if evidence["status"] == "pass":
                atomic(receipt_dir / (evidence["candidate_sha256"] + ".json"), canonical(evidence))
            receipts.append(dict(candidate=item["record_id"], status=evidence["status"]))
        return {"worker": prime_code, "receipts": receipts}
    dest = root / signature
    if dest.exists():
        return verify_release(dest)
    cache = root / ".checkpoints" / signature
    used = 0
    admitted = []
    source_audit = audit(config)
    blockers = list(source_audit["blocked"])
    for src in config["sources"] if mode == "approved" else []:
        if src["url"] not in source_audit["planned_pages"]:
            continue
        try:
            admission(src, catalog())
        except (ValueError, PermissionError, KeyError):
            continue
        file = cache / (src["sha256"] + ".json")
        if file.exists():
            entry = json.loads(file.read_bytes())
        else:
            import datetime

            limit = min(config["page_bytes"], config["total_input_bytes"] - used)
            if limit <= 0:
                blockers.append(dict(source=src["book"], selection=src["sha256"], reason="input_budget"))
                continue
            try:
                text, size = acquire(src, catalog(), limit, deadline)
            except (OSError, ValueError) as exc:
                used += limit
                if isinstance(exc, PermissionError):
                    reason = "rights_changed"
                elif isinstance(exc, ValueError):
                    reason = "content_or_size_check_failed"
                else:
                    reason = "publisher_unavailable"
                blockers.append(dict(source=src["book"], selection=src["sha256"], reason=reason))
                continue
            entry = dict(text=text, bytes=size, acquired_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
            atomic(file, canonical(entry))
        used += entry["bytes"]
        if used > config["total_input_bytes"] or digest(entry["text"].encode()) != src["sha256"]:
            raise ValueError("checkpoint integrity")
        admitted.append(dict(src, **entry))
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        staging = Path(scratch) / "release"
        staging.mkdir(mode=0o700)
        atomic(staging / "source-audit.json", canonical(dict(source_audit, blockers=blockers, mode=mode)))
        atomic(staging / "config.json", canonical(config))
        finish(staging, config, mode, pipeline, admitted, originals, deadline, receipt_dir)
        if sum(p.stat().st_size for p in staging.rglob("*") if p.is_file()) > config["output_bytes"]:
            raise ValueError("release byte limit")
        if time.monotonic() > deadline:
            raise TimeoutError("release deadline")
        staging.rename(dest)
    return verify_release(dest)
