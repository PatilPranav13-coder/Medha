"""Compare a trained pair against their common v1 parent, without updating weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .train_web_requirements import corpus, evaluate
from .web_context import ContextRequirements
from .web_context_eval import CONFIRMATION, FRESH, contrasts
from .web_curriculum import curriculum
from .web_evaluation import TRANSFER
from .web_requirements import WebRequirements, words


def panels(rows: list[tuple[list[str], list[int]]]) -> dict[str, list[tuple[str, list[str]]]]:
    sets = {
        "development": corpus()[1],
        "transfer": TRANSFER,
        "fresh": FRESH,
        "contrasts": contrasts(),
        "confirmation": CONFIRMATION,
    }
    seen = {tuple(x) for x, _ in rows}
    for cases in sets.values():
        for text, _ in cases:
            key = tuple(words(text))
            if key in seen:
                raise ValueError("A training or evaluation request overlaps an evaluation case.")
            seen.add(key)
    return sets


def measure(model: WebRequirements, split: str, cases: list[tuple[str, list[str]]]) -> dict:
    result = evaluate(model, cases)
    predictions = result["cases"]
    if split == "contrasts":
        result["pairs_correct"] = sum(
            left["exact"] and right["exact"]
            for left, right in zip(predictions[::2], predictions[1::2], strict=True)
        )
        result["pairs"] = len(predictions) // 2
    result["extra_features"] = sum(len(set(x["predicted"]) - set(x["expected"])) for x in predictions)
    result["missing_features"] = sum(len(set(x["expected"]) - set(x["predicted"])) for x in predictions)
    return result


def compare(parent_path: Path, parent_sha256: str, candidate: Path, control: Path) -> dict:
    torch.set_num_threads(1)
    trained = json.loads((candidate / "training.json").read_text())
    other = json.loads((control / "training.json").read_text())
    for key in (
        "training_sha256",
        "batch_order_sha256",
        "parent_sha256",
        "parameters",
        "recipe",
        "training_briefs",
        "torch_version",
    ):
        if trained[key] != other[key]:
            raise ValueError("Unmatched training conditions.")
    if trained["parent_sha256"] != parent_sha256 or not trained["bidirectional"] or other["bidirectional"]:
        raise ValueError("Incorrect parent or attention mode.")
    rows = curriculum(trained["recipe"]["data_seed"])
    if (
        len(rows) != trained["training_briefs"]
        or hashlib.sha256(json.dumps(rows).encode()).hexdigest() != trained["training_sha256"]
    ):
        raise ValueError("Training data digest changed.")
    sets = panels(rows)
    report = {**trained, "control_sha256": other["checkpoint_sha256"], "results": {}}
    for name, path, checksum in (
        ("parent", parent_path, parent_sha256),
        ("causal", control / "web-requirements.pt", other["checkpoint_sha256"]),
        ("context", candidate / "web-requirements.pt", trained["checkpoint_sha256"]),
    ):
        model = WebRequirements.load(path, checksum)
        if name == "parent":
            if isinstance(model, ContextRequirements):
                raise ValueError("Expected a v1 parent.")
        else:
            metadata = trained if name == "context" else other
            if not isinstance(model, ContextRequirements) or model.metadata != metadata:
                raise ValueError("Training record disagrees with checkpoint.")
        report["results"][name] = {}
        for split, cases in sets.items():
            result = measure(model, split, cases)
            report["results"][name][split] = result
            print(name, split, result["exact"], "/", result["total"], "pairs", result.get("pairs_correct", "-"))
    (candidate / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    compare(args.base, args.sha256, args.candidate, args.control)
