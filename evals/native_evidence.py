"""Original two-source measurement study on a native CPU decoder. No downloaded data."""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import torch

from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint
from medha_local_llm.posttrain import evaluate, extract, file_hash, optimize, sample_group
from medha_local_llm.preferences import Evidence, Pair, content_digest, digest, load_splits
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import _publish

VERSION = "measurement-study-v1"
STAGES = ("sft", "dpo", "grpo", "validation", "test")
SYSTEM = (
    'Use only the readings. Return JSON with value, unit and sources. For change subtract the first from the '
    'second. For missing or conflicting evidence return only status "missing" or "conflict".'
)


def make_records() -> dict[str, list[dict]]:
    """Split unordered reading pairs first. All paraphrases of a panel stay together."""
    rng = random.Random(421)
    panels = [(unit, a, b) for unit in ("V", "A", "W", "J", "Hz", "Pa")
              for a, b in itertools.combinations(range(1, 13), 2)]
    rng.shuffle(panels)
    results: dict[str, list[dict]] = {stage: [] for stage in STAGES}
    for i, (unit, a, b) in enumerate(panels):
        # 220, 64, 64, 24 and 24 distinct panels.
        stage = STAGES[sum(i >= n for n in (220, 284, 348, 372))]
        split = stage if stage in ("validation", "test") else "train"
        group = digest([unit, a, b])
        for kind in ("first", "second", "missing", "conflict", "change"):
            left, right, absent = rng.sample(("Ash", "Bay", "Oak", "Elm", "Ivy", "Fig"), 3)
            x, y = rng.sample((a, b), 2)
            if kind in ("change", "conflict"):
                right = left
            task = "change" if kind == "change" else "read"
            target = {"second": right, "missing": absent}.get(kind, left)
            records = [[left, x], [right, y]]
            question = rng.choice(("Check this pair.", "Use these observations.", "Review the measurements."))
            text = f"{question}\n[1] {left} {x} {unit}\n[2] {right} {y} {unit}\nTask: {task} {target}"
            # Construct labels separately from the verifier. Bad alternatives can
            # have correct arithmetic but cite the wrong row, or invent evidence.
            if kind in ("first", "second"):
                source = 1 if kind == "first" else 2
                good = {"value": x if source == 1 else y, "unit": unit, "sources": [source]}
                bad = {**good, "sources": [3 - source]}
                reason = "Only the cited observation matches the requested specimen."
            elif kind == "change":
                good = {"value": y - x, "unit": unit, "sources": [1, 2]}
                bad = {**good, "value": x - y}
                reason = "The requested signed change is the later reading minus the earlier one."
            else:
                good = {"status": kind}
                bad = {"value": x, "unit": unit, "sources": [1]}
                reason = "Neither reading is for that specimen." if kind == "missing" else "The readings disagree."
            key = digest([group, kind])
            row = {
                "schema_version": "1.0.0", "record_id": key, "source_split": split,
                "prompt_messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                "chosen": json.dumps(good, separators=(",", ":")),
                "rejected": json.dumps(bad, separators=(",", ":")), "preference_reason": reason,
                "source_metadata": {"evidence": {"target": target, "unit": unit, "operation": task,
                                                 "readings": records}},
            }
            row["provenance"] = {
                "source_dataset": VERSION, "source_record_id": key, "source_revision": "1",
                "source_split": split, "declared_license": "Medha original synthetic study",
                "underlying_license": "Medha original synthetic study", "usage_status": "approved",
                "duplicate_cluster_id": group, "pipeline_version": VERSION, "content_sha256": content_digest(row),
            }
            results[stage].append(row)
    return results


def prepare(directory: Path) -> dict[str, list[Pair]]:
    directory.mkdir(parents=True, exist_ok=False)
    records = make_records()
    paths = {}
    for stage, rows in records.items():
        path = directory / f"{stage}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[stage] = path
    # Audit the partitions together, then keep validation and test out of the training path.
    splits = {}
    seen: set[str] = set()
    for stage, path in paths.items():
        split = stage if stage in ("validation", "test") else "train"
        pairs = load_splits({split: path})[split]
        groups = {pair.group for pair in pairs}
        if seen & groups:
            raise ValueError("A reading panel crossed partitions.")
        seen.update(groups)
        splits[stage] = pairs
    return splits


def texts(rows: list[Pair]) -> Iterable[str]:
    for pair in rows:
        for item in pair.transcript(pair.chosen):
            yield item["content"]


def run(out: Path, seed: int, sft_steps: int, dpo_steps: int, grpo_steps: int,
        sft_lr: float = 0.003, layers: int = 2, alignment: float = 0.0) -> dict:
    torch.manual_seed(seed)
    data = prepare(out)
    tokenizer = ByteBPETokenizer.train(texts(data["sft"]), vocab_size=512, version=2)
    model = MedhaTransformer(ModelConfig(vocab_size=tokenizer.vocab_size, block_size=192, n_embed=64,
                                        n_heads=4, n_kv_heads=2, n_layers=layers, dropout=0.0))
    report = {
        "version": VERSION, "torch": str(torch.__version__), "seed": seed, "layers": layers,
        "parameters": sum(p.numel() for p in model.parameters()), "device": "cpu",
        "partitions": {s: {"count": len(data[s]), "sha256": file_hash(out / f"{s}.jsonl")} for s in STAGES},
        "tokenizer": digest(tokenizer.state()), "stages": {},
    }
    for stage, steps, lr in (("initial", 0, 0), ("sft", sft_steps, sft_lr),
                             ("dpo", dpo_steps, 0.0001), ("grpo", grpo_steps, 0.00005)):
        if stage in ("dpo", "grpo"):
            # Parallel arms of the comparison must start with identical SFT parameters.
            model, tokenizer = load_checkpoint(out / "sft.pt", "cpu")
        stats = optimize(model, tokenizer, data[stage], stage, steps=steps, lr=lr, seed=seed + 1,
                         batch=8, limit=32, alignment=alignment if stage == "sft" else 0.0) if steps else {}
        current = out / f"{stage}.pt"
        _publish(current, model, tokenizer, False)
        model, tokenizer = load_checkpoint(current, "cpu")
        result = {"training": stats, "sha256": file_hash(current),
                  "validation": evaluate(model, tokenizer, data["validation"], 32)}
        report["stages"][stage] = result
        print(stage, json.dumps(result), flush=True)
    with (out / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report


def counterfactual(row: Pair) -> Pair:
    """Keep the question fixed and edit the observations within the held-out panel."""
    evidence = row.evidence
    if evidence is None or row.split != "test":
        raise ValueError("Requires held-out observations.")
    (a, x), (b, y) = evidence.readings
    if evidence.target not in (a, b):
        a = evidence.target
    elif a == b and evidence.operation == "read":
        # Resolve the conflict by attributing one reading to a different specimen.
        a = "Bay" if a == "Ash" else "Ash"
    else:
        x, y = y, x
    revised = Evidence(evidence.target, evidence.unit, ((a, x), (b, y)), evidence.operation)
    introduction = row.prompt[-1]["content"].split("\n", 1)[0]
    question = {"role": "user", "content": introduction + "\n" + revised.table()}
    if revised.accepts(row.chosen):
        raise ValueError("Evidence perturbation must change the answer.")
    return replace(row, prompt=[*row.prompt[:-1], question], evidence=revised,
                   chosen=json.dumps(revised.answer(), separators=(",", ":")), rejected=row.chosen)


@torch.no_grad()
def paired_check(model: MedhaTransformer, tokenizer: ByteBPETokenizer, rows: list[Pair]) -> dict:
    """A fixed guess must never count as sensitivity to the supplied evidence."""
    both = same = original = revised = 0
    for row in rows:
        predictions = []
        for item in (row, counterfactual(row)):
            batch, reward = sample_group(model, tokenizer, item, 1, 32, greedy=True)
            answer = extract(batch.targets[0, batch.mask[0]].tolist(), tokenizer)
            predictions.append((answer, int(reward.item())))
        left, right = predictions
        original += left[1]
        revised += right[1]
        both += left[1] * right[1]
        same += int(left[0] is not None and left[0] == right[0])
    return {"pairs": len(rows), "original": original, "changed": revised, "both_passed": both, "identical_text": same}


def test_once(out: Path) -> dict:
    """Evaluate all previously fixed candidates without changing training or selecting a winner."""
    if (out / "test-results.json").exists():
        raise FileExistsError("Test results already exist.")
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    sealed = out / "test.jsonl"
    if report["version"] != VERSION or any(
        file_hash(out / f"{stage}.jsonl") != report["partitions"][stage]["sha256"] for stage in STAGES
    ):
        raise ValueError("Study or data fingerprint changed.")
    pairs = load_splits({"test": sealed})["test"]
    results = {}
    for stage in ("initial", "sft", "dpo", "grpo"):
        path = out / f"{stage}.pt"
        if file_hash(path) != report["stages"][stage]["sha256"]:
            raise ValueError("Candidate changed after validation.")
        model, tokenizer = load_checkpoint(path, "cpu")
        if digest(tokenizer.state()) != report["tokenizer"]:
            raise ValueError("Tokenizer changed after validation.")
        results[stage] = evaluate(model, tokenizer, pairs, 32)
        results[stage]["perturbation"] = paired_check(model, tokenizer, pairs)
        if results[stage]["passed"] != results[stage]["perturbation"]["original"]:
            raise ValueError("Original answers disagreed across deterministic evaluations.")
    with (out / "test-results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--sft-steps", type=int, default=900)
    parser.add_argument("--sft-lr", type=float, default=0.003)
    parser.add_argument("--alignment", type=float, default=0.0)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dpo-steps", type=int, default=80)
    parser.add_argument("--grpo-steps", type=int, default=80)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.test:
        if (args.out / "test-results.json").exists():
            parser.error("Test results already exist.")
        print(json.dumps(test_once(args.out)))
    else:
        if min(args.sft_steps, args.dpo_steps, args.grpo_steps) < 1:
            parser.error("All stages must have a positive step budget.")
        run(args.out, args.seed, args.sft_steps, args.dpo_steps, args.grpo_steps,
            args.sft_lr, args.layers, args.alignment)


if __name__ == "__main__":
    main()
