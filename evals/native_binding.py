"""A paired study of source attribution in Medha's native autoregressive decoder."""
from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import replace
from pathlib import Path

import torch

from evals import binding_variation as variation
from evals.native_evidence import SYSTEM, counterfactual, texts
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint
from medha_local_llm.posttrain import extract, file_hash, update
from medha_local_llm.preferences import Pair, content_digest, digest, load_splits
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import _publish, _unique_fields, chat_batch

VERSION = "medha-source-binding-v1"
UNITS = ("V", "A", "J", "Pa", "Hz", "W")
LABELS = variation.FAMILIAR
UNSEEN = ("Quartz", "Topaz", "Mica", "Nickel", "Zinc", "Silver", "Tin", "Copper")
PARTITIONS = ("train", "validation", "test")
ARMS = ("control", "guided", "fields")
STEPS = 2400
SEED = 133
BATCH = 8


def panel(split: str, a: int, b: int, unit: str, rng: random.Random) -> list[dict]:
    """Ask for different specimens with identical readings to break position shortcuts."""
    first, second, missing = rng.sample(LABELS, 3)
    x, y = rng.sample((a, b), 2)
    intro = rng.choice(("Check this pair.", "Use these observations.", "Review the measurements."))
    group = digest(sorted((a, b)))
    rows = []
    for kind in ("first", "second", "missing", "conflict", "change"):
        right = first if kind in ("conflict", "change") else second
        operation = "change" if kind == "change" else "read"
        target = {"second": second, "missing": missing}.get(kind, first)
        prompt = f"{intro}\n[1] {first} {x} {unit}\n[2] {right} {y} {unit}\nTask: {operation} {target}"
        # Build the labels without invoking the grading code.
        if kind in ("first", "second"):
            source = 1 if kind == "first" else 2
            good = {"value": x if source == 1 else y, "unit": unit, "sources": [source]}
            bad = {**good, "sources": [3 - source]}
            why = "The alternative cites the other specimen."
        elif kind == "change":
            good = {"value": y - x, "unit": unit, "sources": [1, 2]}
            bad = {**good, "value": x - y}
            why = "The later observation minus the earlier one gives the signed change."
        else:
            good = {"status": kind}
            bad = {"value": x, "unit": unit, "sources": [1]}
            why = "No observation matches." if kind == "missing" else "Two readings for one specimen disagree."
        key = digest([VERSION, group, kind, unit])
        record = {
            "schema_version": "1.0.0", "record_id": key, "source_split": split, "preference_reason": why,
            "prompt_messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "chosen": json.dumps(good, separators=(",", ":")), "rejected": json.dumps(bad, separators=(",", ":")),
            "source_metadata": {"evidence": {"readings": [[first, x], [right, y]], "target": target,
                                              "unit": unit, "operation": operation}},
        }
        record["provenance"] = {
            "source_dataset": VERSION, "source_revision": "1", "source_record_id": key, "source_split": split,
            "pipeline_version": VERSION, "duplicate_cluster_id": group, "usage_status": "approved",
            "declared_license": "Medha original synthetic study",
            "underlying_license": "Medha original synthetic study",
            "content_sha256": content_digest(record),
        }
        rows.append(record)
    return rows


def dataset(*, varied: bool = False) -> dict[str, list[dict]]:
    """All values exceed the earlier study's maximum. Even changing units cannot move a pair across splits."""
    rng = random.Random(2305 if varied else 1703)
    groups = list(itertools.combinations(range(31, 47) if varied else range(13, 29), 2))
    rng.shuffle(groups)
    result: dict[str, list[dict]] = {split: [] for split in PARTITIONS}
    for i, (x, y) in enumerate(groups):
        split = "train" if i < 72 else "validation" if i < 96 else "test"
        for unit in UNITS if split == "train" else (UNITS[i % len(UNITS)],):
            result[split].extend(panel(split, x, y, unit, rng))
    return result


def prepare(out: Path, *, varied: bool = False) -> dict[str, list[Pair]]:
    out.mkdir(parents=True, exist_ok=False)
    paths = {}
    for split, rows in dataset(varied=varied).items():
        path = out / (split + ".jsonl")
        with path.open("x", encoding="utf8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        paths[split] = path
    return load_splits(paths)


def initialize(out: Path, *, varied: bool = False) -> None:
    pairs = prepare(out, varied=varied)
    torch.manual_seed(SEED)
    tok = ByteBPETokenizer.train(texts(pairs["train"]), vocab_size=512, version=2)
    model = MedhaTransformer(ModelConfig(vocab_size=tok.vocab_size, block_size=192, n_layers=3, n_embed=64,
                                        n_heads=4, n_kv_heads=2, dropout=0.0))
    _publish(out / "initial.pt", model, tok, False)
    plan = {"version": VERSION, "seed": SEED, "steps": STEPS, "batch": BATCH, "lr": 0.001,
            "torch": str(torch.__version__), "parameters": sum(p.numel() for p in model.parameters()),
            "tokenizer": digest(tok.state()), "initial": file_hash(out / "initial.pt"),
            "data": {s: file_hash(out / (s + ".jsonl")) for s in PARTITIONS},
            "sizes": {s: len(pairs[s]) for s in PARTITIONS}, "arms": {"control": 0.0, "guided": 0.4}}
    if varied:
        augmented = variation.vary_training(pairs["train"], SEED)
        plan.update(version=variation.VERSION, arms={"fixed": 0.4, "varied": 0.4},
                    training_prompts=digest([pair.prompt for pair in augmented]))
    save(out / "plan.json", plan)


def save(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def checked_plan(out: Path) -> dict:
    plan = json.loads((out / "plan.json").read_text("utf8"))
    if (plan["version"] not in (VERSION, variation.VERSION) or plan["initial"] != file_hash(out / "initial.pt")
            or any(plan["data"][s] != file_hash(out / (s + ".jsonl")) for s in PARTITIONS)):
        raise ValueError("The original study inputs changed.")
    return plan


def train_arm(out: Path, arm: str) -> None:
    from medha_local_llm.source_supervision import field_positions, source_loss, source_positions

    plan = checked_plan(out)
    varied = plan["version"] == variation.VERSION
    if arm not in (variation.ARMS if varied else ARMS) or any((out / (arm + ext)).exists() for ext in (".pt", ".json")):
        raise ValueError("Choose an untrained arm.")
    model, tok = load_checkpoint(out / "initial.pt", "cpu")
    if digest(tok.state()) != plan["tokenizer"]:
        raise ValueError("Unexpected tokenizer.")
    torch.manual_seed(plan["seed"])
    rows = load_splits({"train": out / "train.jsonl"})["train"]
    if arm == "varied":
        rows = variation.vary_training(rows, plan["seed"])
        if digest([pair.prompt for pair in rows]) != plan["training_prompts"]:
            raise ValueError("Training augmentation changed after preparation.")
    # Pre-encode in original record order to replay the same mini-batch draws.
    inputs, labels, mask = chat_batch(tok, [r.transcript(r.chosen) for r in rows], model.config.block_size)
    anchors = source_positions(rows, tok, inputs)
    # Field supervision is a follow-up to the matched control and guided arms.
    # Leave the original comparison plan intact and reuse its guided weight.
    fields = field_positions(rows, tok, inputs, labels) if arm == "fields" or varied else None
    strength = plan["arms"]["guided" if arm == "fields" else arm]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=0.0)
    rng = random.Random(plan["seed"])
    for step in range(1, plan["steps"] + 1):
        ids = torch.tensor(rng.choices(range(len(rows)), k=plan["batch"]))
        tokens, targets, selected = inputs[ids], labels[ids], mask[ids]
        if strength:
            loss = source_loss(model, tokens, targets, selected, anchors[ids], strength,
                               fields=fields[ids] if fields is not None else None)
        else:
            _, loss = model(tokens, targets, loss_mask=selected)
        update(loss, optimizer, model)
        if step % 400 == 0:
            print(arm, step, round(loss.item(), 5), flush=True)
    if checked_plan(out) != plan:
        raise ValueError("Study inputs changed during training.")
    path = out / (arm + ".pt")
    _publish(path, model, tok, False)
    report = {"plan": digest(plan), "arm": arm, "sha256": file_hash(path)}
    model, tok = load_checkpoint(path, "cpu")
    validation = load_splits({"validation": out / "validation.jsonl"})["validation"]
    report["validation"] = score(model, tok, validation, paired=False)
    save(out / (arm + ".json"), report)
    print(json.dumps(report), flush=True)


@torch.no_grad()
def predict(model: MedhaTransformer, tok: ByteBPETokenizer, rows: list[Pair]) -> list[str | None]:
    """Only role-tagged input goes to the decoder. Bucket equal lengths to avoid feeding padding."""
    model.eval()
    batches: dict[int, list[tuple[int, list[int]]]] = {}
    for i, row in enumerate(rows):
        ids = tok.encode_chat(row.prompt, add_assistant_prompt=True)
        if len(ids) + 32 > model.config.block_size:
            raise ValueError("Evaluation requires the full question.")
        batches.setdefault(len(ids), []).append((i, ids))
    answers: list[str | None] = [None] * len(rows)
    for start, group in batches.items():
        for offset in range(0, len(group), 16):
            chunk = group[offset:offset + 16]
            tokens = torch.tensor([ids for _, ids in chunk])
            outputs = model.generate(tokens, max_new_tokens=32, temperature=1.0, top_k=1, top_p=1.0,
                                     eos_token_id=tok.eos_token_id)
            for (index, _), output in zip(chunk, outputs[:, start:].tolist(), strict=True):
                if tok.eos_token_id in output:
                    output = output[:output.index(tok.eos_token_id) + 1]
                answers[index] = extract(output, tok)
    return answers


def rename_specimens(row: Pair) -> Pair:
    """Change only the specimen vocabulary. Values, assignments and correct answers must be invariant."""
    evidence = row.evidence
    if row.split != "test" or evidence is None:
        raise ValueError("Renaming is reserved for held-out measurements.")
    mapping = dict(zip(LABELS, UNSEEN, strict=True))
    revised = replace(evidence, target=mapping[evidence.target],
                      readings=tuple((mapping[name], value) for name, value in evidence.readings))
    if revised.answer() != evidence.answer():
        raise ValueError("Renaming changed the answer.")
    header = row.prompt[-1]["content"].split("\n", 1)[0]
    prompt = [*row.prompt[:-1], {"role": "user", "content": header + "\n" + revised.table()}]
    return replace(row, evidence=revised, prompt=prompt)


def score(model: MedhaTransformer, tok: ByteBPETokenizer, rows: list[Pair], *, paired: bool) -> dict:
    if not rows:
        raise ValueError("No evaluation examples.")
    revised = [counterfactual(row) for row in rows] if paired else []
    renamed = [rename_specimens(row) for row in rows] if paired else []
    answers = predict(model, tok, rows + revised + renamed)
    groups: dict[str, dict] = {}
    # On the holdout, the same two observations have three different read requests.
    # Only an answer that follows the requested label can pass all three.
    tables: dict[tuple, list[tuple[str, bool]]] = {}
    components = {"value": 0, "unit": 0, "sources": 0}
    for i, row in enumerate(rows):
        evidence = row.evidence
        if evidence is None:
            raise ValueError("Measurement required.")
        kind = evidence.answer().get("status", evidence.operation)
        stats = groups.setdefault(kind, {"total": 0, "passed": 0})
        stats["total"] += 1
        answer = answers[i]
        ok = answer is not None and evidence.accepts(answer)
        stats["passed"] += int(ok)
        if paired:
            if evidence.operation == "read" and evidence.readings[0][0] != evidence.readings[1][0]:
                key = (evidence.unit, evidence.readings)
                tables.setdefault(key, []).append((evidence.target, ok))
            if kind == "read":
                # Per-field diagnostics cannot rescue a failed response. Compare canonical
                # JSON to avoid Python's equality between true, 1 and 1.0.
                try:
                    parsed = json.loads(answer or "", object_pairs_hook=_unique_fields)
                    if isinstance(parsed, dict) and parsed.keys() == components.keys():
                        parts = {k: digest(parsed[k]) == digest(evidence.answer()[k]) for k in components}
                        for k, correct_part in parts.items():
                            components[k] += int(correct_part)
                except (ValueError, RecursionError):
                    pass
            other = answers[len(rows) + i]
            correct = other is not None and revised[i].evidence.accepts(other)
            alias = answers[len(rows) * 2 + i]
            invariant = alias is not None and evidence.accepts(alias)
            for key, flag in (("both", ok and correct), ("changed", correct),
                              ("renamed", invariant), ("both_names", ok and invariant),
                              ("same", answer is not None and answer == other)):
                stats[key] = stats.get(key, 0) + int(flag)
    result = {"categories": groups, **{k: sum(g[k] for g in groups.values()) for k in next(iter(groups.values()))}}
    if paired:
        for (_, readings), entries in tables.items():
            names = {name for name, _ in entries}
            if len(entries) != 3 or len(names) != 3 or not {n for n, _ in readings} <= names:
                raise ValueError("Incomplete or repeated specimen queries.")
        result["read_fields"] = components
        result["tables"] = len(tables)
        result["all_three"] = sum(all(ok for _, ok in entries) for entries in tables.values())
    return result


def evaluate_once(out: Path) -> dict:
    dest = out / "test-results.json"
    if dest.exists():
        raise FileExistsError("Test report already exists.")
    plan = checked_plan(out)
    candidates = {}
    varied = plan["version"] == variation.VERSION
    for arm in variation.ARMS if varied else ARMS:
        report = json.loads((out / (arm + ".json")).read_text("utf8"))
        if (report["plan"] != digest(plan) or report["arm"] != arm
                or file_hash(out / (arm + ".pt")) != report["sha256"]):
            raise ValueError("Candidate or comparison plan changed.")
        candidates[arm] = report["sha256"]
    rows = load_splits({"test": out / "test.jsonl"})["test"]
    results = {}
    for arm, sha in candidates.items():
        model, tok = load_checkpoint(out / (arm + ".pt"), "cpu")
        if digest(tok.state()) != plan["tokenizer"]:
            raise ValueError("Candidate tokenizer changed.")
        results[arm] = {"sha256": sha, **score(model, tok, rows, paired=True)}
        if varied:
            results[arm]["transfer"] = {
                variant: score(model, tok, variation.transfer(rows, variant), paired=False)
                for variant in ("short", "new_words", "shared_endings", "longer_request")
            }
    if checked_plan(out) != plan or any(file_hash(out / (s + ".pt")) != sha for s, sha in candidates.items()):
        raise ValueError("Study inputs changed during evaluation.")
    save(dest, results)
    return results


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("action", choices=("prepare", "prepare-variation", *ARMS, *variation.ARMS, "test"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action in {"prepare", "prepare-variation"}:
        initialize(args.out, varied=args.action == "prepare-variation")
    elif args.action == "test":
        print(json.dumps(evaluate_once(args.out)))
    else:
        train_arm(args.out, args.action)


if __name__ == "__main__":
    main()
