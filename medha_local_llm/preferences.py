"""Auditable local preference records and an evidence verifier independent of model weights."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medha_local_llm.train import Conversation, _unique_fields, _validate_chat

SPLITS = ("train", "validation", "test")
UNITS = ("V", "A", "W", "N", "K", "Pa", "Hz", "m", "s", "g", "J")


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Evidence:
    """Two labelled observations in the same unit. The checker never calls a tool."""

    target: str
    unit: str
    readings: tuple[tuple[str, int], ...]
    operation: str

    @classmethod
    def parse(cls, data: dict) -> Evidence:
        if not isinstance(data, dict) or set(data) != {"target", "unit", "readings", "operation"}:
            raise ValueError("Invalid evidence fields.")
        target, rows = data["target"], data["readings"]
        if (data["unit"] not in UNITS or data["operation"] not in ("read", "change")
                or not isinstance(rows, list) or len(rows) != 2):
            raise ValueError("Unsupported measurement.")
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2 or type(row[1]) is not int
                    or not -1_000_000 <= row[1] <= 1_000_000):
                raise ValueError("Invalid observation.")
        for name in [target, rows[0][0], rows[1][0]]:
            if not isinstance(name, str) or not name.isascii() or not name.isalpha() or len(name) > 24:
                raise ValueError("Invalid sample label.")
        return cls(target, data["unit"], tuple((name, number) for name, number in rows), data["operation"])

    def table(self) -> str:
        lines = [f"[{i}] {name} {value} {self.unit}" for i, (name, value) in enumerate(self.readings, 1)]
        return "\n".join([*lines, f"Task: {self.operation} {self.target}"])

    def answer(self) -> dict:
        matches = [(i, value) for i, (name, value) in enumerate(self.readings, 1) if name == self.target]
        if not matches or (self.operation == "change" and len(matches) < 2):
            return {"status": "missing"}
        if self.operation == "change":
            return {"value": matches[1][1] - matches[0][1], "unit": self.unit, "sources": [1, 2]}
        if len({val for _, val in matches}) > 1:
            return {"status": "conflict"}
        return {"value": matches[0][1], "unit": self.unit, "sources": [i for i, _ in matches]}

    def accepts(self, response: str) -> bool:
        """Compare canonical JSON so true, 1.0 and 1 cannot substitute for one another."""
        if len(response) > 2048:
            return False
        try:
            parsed = json.loads(response, object_pairs_hook=_unique_fields)
            return digest(parsed) == digest(self.answer())
        except (ValueError, RecursionError):
            return False


@dataclass(frozen=True)
class Pair:
    prompt: Conversation
    chosen: str
    rejected: str
    group: str
    evidence: Evidence | None
    split: str = "train"

    def transcript(self, answer: str) -> Conversation:
        return [*self.prompt, {"role": "assistant", "content": answer}]


def content_digest(row: dict) -> str:
    # Bind the two alternatives, their order, and the independent grading inputs.
    return digest({k: v for k, v in row.items() if k != "provenance"})


def _pair(row: dict, split: str) -> Pair:
    required = {"schema_version", "record_id", "prompt_messages", "chosen", "rejected",
                "preference_reason", "source_split", "provenance"}
    if not isinstance(row, dict) or not required <= row.keys() <= required | {"source_metadata", "task_type"}:
        raise ValueError("Unknown preference record schema.")
    origin = row["provenance"]
    if (row["schema_version"] != "1.0.0" or row["source_split"] != split or not isinstance(origin, dict)
            or origin.get("source_split") != split or origin.get("usage_status") != "approved"
            or origin.get("source_record_id") != row["record_id"]
            or origin.get("content_sha256") != content_digest(row)):
        raise ValueError("Unapproved, changed or incorrectly partitioned example.")
    for field in ("source_dataset", "source_revision", "source_record_id", "pipeline_version",
                  "declared_license", "underlying_license", "duplicate_cluster_id"):
        value = origin.get(field)
        if not isinstance(value, str) or normalized(value) in ("", "unknown", "none", "pending"):
            raise ValueError("Incomplete source review.")
    if not isinstance(row["preference_reason"], str) or not row["preference_reason"].strip():
        raise ValueError("Missing preference reason.")
    prompt = row["prompt_messages"]
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Missing prompt.")
    chosen, rejected = row["chosen"], row["rejected"]
    for text in (chosen, rejected):
        _validate_chat([*prompt, {"role": "assistant", "content": text}])
    if prompt[-1]["role"] != "user" or normalized(chosen) == normalized(rejected):
        raise ValueError("Invalid preference comparison.")
    meta = row.get("source_metadata", {})
    if not isinstance(meta, dict) or set(meta) - {"evidence"}:
        raise ValueError("Invalid grading metadata.")
    evidence = Evidence.parse(meta["evidence"]) if "evidence" in meta else None
    if evidence:
        # Require the observations to be the only table in the current request.
        # A hidden extra row could make a superficially valid label ambiguous.
        introduction, _, table = prompt[-1]["content"].partition("\n")
        if (not introduction.strip() or "[" in introduction or table != evidence.table()
                or not evidence.accepts(chosen) or evidence.accepts(rejected)):
            raise ValueError("Preference conflicts with observations.")
    return Pair(prompt, chosen, rejected, normalized(origin["duplicate_cluster_id"]), evidence, split)


def load_splits(paths: dict[str, Path]) -> dict[str, list[Pair]]:
    """Reject copied prompts, resurfacing records and source families crossing a split."""
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    groups: dict[str, str] = {}
    result: dict[str, list[Pair]] = {}
    for split, path in paths.items():
        if split not in SPLITS:
            raise ValueError("Unknown partition.")
        rows: list[Pair] = []
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    row: dict[str, Any] = json.loads(line, object_pairs_hook=_unique_fields)
                    pair = _pair(row, split)
                    identity = normalized(row["record_id"])
                    prompt = digest([(turn["role"], normalized(turn["content"])) for turn in pair.prompt])
                    if (identity in seen_ids or prompt in seen_prompts
                            or groups.setdefault(pair.group, split) != split):
                        raise ValueError("Overlapping data.")
                    seen_ids.add(identity)
                    seen_prompts.add(prompt)
                    rows.append(pair)
                except (TypeError, ValueError, RecursionError):
                    # Report only the location. Training material may be private.
                    raise ValueError(f"Invalid or duplicate {split} record at line {line_no}.") from None
        if not rows:
            raise ValueError(f"Empty {split} partition.")
        result[split] = rows
    return result
