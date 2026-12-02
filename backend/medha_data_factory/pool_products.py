"""Explicit product contracts for shards and native training export."""

from __future__ import annotations

import json
import re
from functools import lru_cache

from jsonschema import Draft202012Validator

from .core import SCHEMA_ROOT, sha256_text


@lru_cache
def validator(product: str) -> Draft202012Validator:
    if product not in {"pretraining", "sft", "preference", "evaluation"}:
        raise ValueError("unknown product")
    return Draft202012Validator(json.loads((SCHEMA_ROOT / f"{product}.schema.json").read_text()))


def product_of(row: dict) -> str:
    markers = {"pretraining": "text", "sft": "messages", "preference": "chosen", "evaluation": "rubric"}
    matches = [k for k, v in markers.items() if v in row]
    if len(matches) != 1:
        raise ValueError("ambiguous or unknown product")
    return matches[0]


def body_hash(row: dict) -> str:
    product = product_of(row)
    if row.get("provenance", {}).get("hash_format") == "typed-body-v1":
        from .pool_sources import canonical, digest

        return digest(canonical({k: v for k, v in row.items() if k not in {"record_id", "task_id", "provenance"}}))
    if product == "pretraining":
        return sha256_text(row["text"])
    if product == "sft":
        return sha256_text("\n".join(m["content"] for m in row["messages"]))
    parts = [m["content"] for m in row["prompt_messages"]]
    parts.extend([row["chosen"], row["rejected"]] if product == "preference" else [row["reference_answer"]])
    return sha256_text("\n".join(parts))


def validate(row: dict, expected: str, *, legacy: bool = False) -> None:
    if product_of(row) != expected:
        raise ValueError("mixed product export")
    if legacy and expected == "pretraining" and set(row) == {"record_id", "text", "dataset_split"}:
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("empty legacy text")
        return
    validator(expected).validate(row)
    p = row["provenance"]
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", p["source_revision"] or ""):
        raise ValueError("immutable source revision required")
    if p["content_sha256"] != body_hash(row):
        raise ValueError("content digest mismatch")
    if expected == "sft":
        roles = [m["role"] for m in row["messages"]]
        if roles and roles[0] == "system":
            roles = roles[1:]
        if not roles or len(roles) % 2 or roles != ["user", "assistant"] * (len(roles) // 2):
            raise ValueError("orphan or unsupported conversation turn")
        if any(not m["content"].strip() for m in row["messages"]):
            raise ValueError("empty conversation turn")
    trajectory = row.get("source_metadata", {}).get("trajectory")
    if trajectory is not None:
        from .pool_sources import CONFIG

        schema = json.loads((CONFIG.parent / "tool-trajectory-v1.schema.json").read_bytes())
        Draft202012Validator(schema).validate(trajectory)
        events = trajectory["events"]
        first, second = events
        recovery = second["tool"] == "instrument.read"
        if (
            expected != "sft"
            or trajectory["final_answer"] != row["messages"][-1]["content"]
            or [e["call_id"] for e in events] != ["call-1", "call-2"]
            or first["arguments"] != second["arguments"]
            or (first["tool"], first["permission"], first["observation"])
            != ("cache.read", "allowed", {"error": "missing"})
            or (
                recovery
                and (
                    second["permission"] != "allowed"
                    or set(second["observation"]) != {"value", "unit"}
                    or second["observation"]["unit"] != "K"
                    or type(second["observation"]["value"]) != int
                )
            )
            or (
                not recovery
                and (second["tool"], second["permission"], second["observation"])
                != ("request_approval", "pending", {"status": "pending"})
            )
        ):
            raise ValueError("invalid simulated tool trajectory")
    if expected == "preference" and (
        row["chosen"].strip() == row["rejected"].strip() or not row["preference_reason"].strip()
    ):
        raise ValueError("unjustified preference")
    if expected == "evaluation" and row["split"] != "test":
        raise ValueError("evaluation must be sealed")


def enforce_mixture(accepted: list[dict], maximum: float) -> None:
    if not 0 <= maximum <= 0.15:
        raise ValueError("invalid mixture ceiling")
    if (
        sum(bool(r.get("synthetic") or r.get("source_metadata", {}).get("synthetic")) for r in accepted)
        > len(accepted) * maximum
    ):
        raise ValueError("synthetic mixture exceeds engineering release limit")
