"""Controlled CPU-scale Nivo chat experiment on original, reproducible examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import torch

from medha_local_llm import coding_pilot, train
from medha_local_llm.model import MedhaTransformer, load_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer, TOKENIZER_VERSION, TOKENIZER_VERSIONS
from medha_local_llm.train import Conversation

# First two variants augment a known response. Last variant is a prompt-only test.
GREETINGS = (
    ("Hi", "Hello Nivo", "Hi Nivo"),
    ("Who are you?", "Tell me your name.", "What do I call you?"),
    ("How are you trained?", "Describe how you learn.", "Explain your training."),
    ("What is AI?", "Define artificial intelligence.", "What does artificial intelligence mean?"),
    ("Define a transformer.", "Explain transformers.", "How does a transformer work?"),
    ("Any coding advice?", "Give me a coding tip.", "Can you share a programming tip?"),
    ("Explain Python.", "Describe Python.", "Tell me about Python."),
    ("How should I study?", "How do I learn a new topic?", "Give me study advice."),
    ("What are your abilities?", "Describe your capabilities.", "What can you help with?"),
)
# Substitute numbers into equations only. No numerical answer is claimed.
FORMULAS = (
    ("force", "mass", "kg", "acceleration", "m/s²", "F", "*", "N"),
    ("pressure", "force", "N", "area", "m²", "p", "/", "Pa"),
    ("speed", "distance", "m", "time", "s", "v", "/", "m/s"),
    ("voltage", "current", "A", "resistance", "Ω", "V", "*", "V"),
)


def dialogue(*parts: str) -> Conversation:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": part}
            for i, part in enumerate(parts)]


def fixtures() -> tuple[list[Conversation], dict[str, list[Conversation]]]:
    training = train.parse_conversations((train.ROOT / "data/training.txt").read_text(encoding="utf-8"))
    probes: dict[str, list[Conversation]] = defaultdict(list)
    for row, (first, second, held) in zip(training.copy(), GREETINGS, strict=True):
        answer = row[-1]["content"]
        training.extend([dialogue(first, answer), dialogue(second, answer)])
        probes["starter_rephrased"].append(dialogue(held, answer))

    examples, unseen = coding_pilot.tasks()
    for tasks, templates, target in (
        (examples, coding_pilot.TRAINING_PROMPTS, training),
        (unseen, (coding_pilot.TRAINING_PROMPTS[0],), probes["python"]),
        (unseen, (coding_pilot.NEW_PHRASING,), probes["python_rephrased"]),
    ):
        for task in tasks:
            for template in templates:
                prompt = template.format(operation=task.operation, value=task.value)
                target.append(dialogue(prompt, task.answer))

    for x in range(1, 10):
        for y in range(1, 10):
            # Split ordered input pairs before emitting wording or language variants.
            held_out = (x + 2 * y) % 5 == 0
            for quantity, left, u, right, v, symbol, op, unit in FORMULAS:
                values = f"{left} {x} {u} and {right} {y} {v}"
                answer = f"{symbol} = ({x} {op} {y}) {unit}"
                row = dialogue(f"Substitute for {quantity} with {values}. Leave unevaluated.", answer)
                if held_out:
                    probes["equation"].append(row)
                    probes["equation_rephrased"].append(dialogue(
                        f"For {values}, show the {quantity} formula with numbers.", answer))
                else:
                    training.extend([row, dialogue(f"Show {quantity} substitution for {values}.", answer)])

            for label, reading in (("A", x), ("B", y)):
                for language, setup, ack, question in (
                    ("en", f"Readings: A = {x} V, B = {y} V.", "Understood.", f"What was {label}?"),
                    ("hi", f"माप: A = {x} V, B = {y} V।", "ठीक है।", f"{label} का मान क्या है?"),
                ):
                    target = probes[f"recall_{language}"] if held_out else training
                    target.append(dialogue(setup, ack, question, f"{reading} V"))

    prompts = {json.dumps(row[:-1], sort_keys=True) for row in training}
    if any(json.dumps(row[:-1], sort_keys=True) in prompts for rows in probes.values() for row in rows):
        raise ValueError("A held-out prompt is in the training split.")
    return training, dict(probes)


def transfer_fixtures() -> dict[str, list[Conversation]]:
    """New wording for the same reserved combinations. Never used for selection."""
    groups: dict[str, list[Conversation]] = defaultdict(list)
    for task in coding_pilot.tasks()[1]:
        question = coding_pilot.PARAPHRASE.format(operation=task.operation, value=task.value)
        groups["python"].append(dialogue(question, task.answer))
    for x in range(1, 10):
        for y in range(1, 10):
            if (x + 2 * y) % 5:
                continue
            for quantity, left, u, right, v, symbol, op, unit in FORMULAS:
                question = f"Substitute for {quantity}. Given {left} {x} {u}, {right} {y} {v}."
                groups["equation"].append(dialogue(question, f"{symbol} = ({x} {op} {y}) {unit}"))
            for label, value in (("A", x), ("B", y)):
                groups["recall_en"].append(dialogue(
                    f"Readings: A = {x} V, B = {y} V.", "Understood.", f"Reading for {label}?", f"{value} V"))
                groups["recall_hi"].append(dialogue(
                    f"माप: A = {x} V, B = {y} V।", "ठीक है।", f"{label} का माप?", f"{value} V"))
    return dict(groups)


def workspace_rows(
    rows: list[Conversation], anchor: date, *, training: bool = False,
) -> list[Conversation]:
    """Mirror the compact workspace prompt without conditioning on the evaluation date."""
    template = (train.ROOT.parent / "prompts/native-system.md").read_text(encoding="utf-8").strip()
    if "{{CURRENT_DATE}}" not in template:
        raise ValueError("Native prompt needs a date placeholder for this experiment.")
    result = []
    for index, row in enumerate(rows):
        # Rotate earlier dates only in training. Keep every original question,
        # reference answer, and split fixed across the two conditions.
        day = anchor - timedelta(days=1 + index % 14) if training else anchor
        prompt = template.replace("{{CURRENT_DATE}}", day.isoformat())
        result.append([{"role": "system", "content": prompt}, *row])
    return result


def serialize(rows: list[Conversation]) -> bytes:
    return "".join(json.dumps({"messages": row}, ensure_ascii=False) + "\n" for row in rows).encode()


@torch.inference_mode()
def score(
    net: MedhaTransformer, vocab: ByteBPETokenizer, probes: dict[str, list[Conversation]],
) -> dict:
    """Check the entire last reply including EOS. Never run generated code."""
    net.eval()
    results = {}
    for group, rows in probes.items():
        matches = 0
        nll = 0.0
        count = 0
        for row in rows:
            prompt = vocab.encode_chat(row[:-1], add_assistant_prompt=True)
            answer = [*vocab.encode(row[-1]["content"]), vocab.eos_token_id]
            if len(prompt) + len(answer) > net.config.block_size:
                raise ValueError("Evaluation example does not fit the generation context.")
            x = torch.tensor([prompt + answer[:-1]])
            logits, _ = net(x)
            scores = logits[0, len(prompt) - 1:]
            nll += float(torch.nn.functional.cross_entropy(scores, torch.tensor(answer), reduction="sum"))
            count += len(answer)
            # For a causal model, all greedy prefix predictions matching is
            # equivalent to generating the whole reply exactly. No partial credit.
            matches += int(scores.argmax(-1).tolist() == answer)
        results[group] = {"exact": matches, "total": len(rows), "targets": count, "nll": nll}
    loss = sum(r["nll"] for r in results.values()) / sum(r["targets"] for r in results.values())
    if not math.isfinite(loss):
        raise ValueError("Non-finite evaluation loss.")
    return {"final_turn_loss": loss, "exact": sum(r["exact"] for r in results.values()),
            "total": sum(r["total"] for r in results.values()), "groups": results}


@torch.inference_mode()
def replay(checkpoint: Path, transfer: bool = False, workspace_date: date | None = None) -> dict:
    """Generate from prompts alone, with the checkpoint's actual KV cache."""
    net, vocab = load_checkpoint(checkpoint, "cpu")
    tests = transfer_fixtures() if transfer else fixtures()[1]
    groups = {}
    for name, rows in tests.items():
        if workspace_date:
            rows = workspace_rows(rows, workspace_date)
        exact = 0
        for row in rows:
            prefix = vocab.encode_chat(row[:-1], add_assistant_prompt=True)
            tokens = net.generate(torch.tensor([prefix]), net.config.block_size - len(prefix),
                                  top_k=1, top_p=1.0, eos_token_id=vocab.eos_token_id)
            expected = [*vocab.encode(row[-1]["content"]), vocab.eos_token_id]
            exact += int(tokens[0, len(prefix):].tolist() == expected)
        groups[name] = {"exact": exact, "total": len(rows)}
    return {**({"workspace_date": workspace_date.isoformat()} if workspace_date else {}),
            "tokenizer_version": vocab.version, "groups": groups, "transfer": transfer,
            "exact": sum(group["exact"] for group in groups.values()),
            "total": sum(group["total"] for group in groups.values())}


def run(
    out: Path, version: int, steps: int, source: Path | None = None, weight: float = 0.0,
    *, workspace_date: date | None = None, batch_seed: int | None = None,
    tokenizer_corpus: Path | None = None, vocab_size: int = 640,
) -> dict:
    if source and tokenizer_corpus:
        raise ValueError("A warm start must reuse the checkpoint vocabulary.")
    rows, tests = fixtures()
    if workspace_date:
        rows = workspace_rows(rows, workspace_date, training=True)
        tests = {name: workspace_rows(group, workspace_date) for name, group in tests.items()}
    out.mkdir(parents=True, exist_ok=False)
    dataset = out / "train.jsonl"
    dataset.write_bytes(serialize(rows))
    checkpoint = out / f"nivo-v{version}.pt"
    warm = ["--warm-start", str(source)] if source else []
    files = ["--tokenizer-corpus", str(tokenizer_corpus)] if tokenizer_corpus else []
    if batch_seed is not None:
        files.extend(["--batch-seed", str(batch_seed)])
    train.main([*warm, *files, "--numeric-copy-weight", str(weight), "--corpus", str(dataset),
                "--format", "jsonl", "--checkpoint", str(checkpoint),
                "--tokenizer-version", str(version), "--vocab-size", str(vocab_size), "--block-size", "192",
                "--steps", str(steps), "--n-embed", "96", "--n-layers", "3", "--n-heads", "4",
                "--batch-size", "16", "--learning-rate", "0.0008" if source else "0.0015"])
    net, vocab = load_checkpoint(checkpoint, "cpu")
    provenance = torch.load(checkpoint, weights_only=True, map_location="cpu")["training"]
    if vocab.version != version or hashlib.sha256(dataset.read_bytes()).hexdigest() != provenance["corpus_sha256"]:
        raise ValueError("Training provenance mismatch.")
    torch.manual_seed(provenance["seed"])
    if source:
        initial, original = load_checkpoint(source, "cpu")
        if original.state() != vocab.state():
            raise ValueError("A warm start must keep every token ID.")
    else:
        initial = MedhaTransformer(net.config)
    report = {
        "training": provenance, "vocabulary_size": vocab.vocab_size,
        "parameters": sum(p.numel() for p in net.parameters()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "evaluation_sha256": hashlib.sha256(b"".join(serialize(rows) for rows in tests.values())).hexdigest(),
        "initial": score(initial, vocab, tests), "reloaded": score(net, vocab, tests),
    }
    if workspace_date:
        report["workspace_date"] = workspace_date.isoformat()
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New directory for a training run.")
    mode.add_argument("--replay", type=Path, help="Generate all held-out answers from an existing checkpoint.")
    parser.add_argument("--transfer", action="store_true", help="Replay only the separate wording probes.")
    parser.add_argument("--tokenizer-version", choices=TOKENIZER_VERSIONS, type=int)
    parser.add_argument("--tokenizer-corpus", type=Path)
    parser.add_argument("--vocab-size", type=int, default=640)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-seed", type=int, help="Use the same row sequence across different prompt lengths.")
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--workspace-date", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Evaluate with the native system prompt on this date. "
                             "Training rotates over the preceding 14 days.")
    parser.add_argument("--numeric-copy-weight", type=float, default=0.0)
    torch.set_num_threads(1)
    args = parser.parse_args()
    if args.transfer and not args.replay:
        parser.error("--transfer requires --replay.")
    if not args.replay and args.tokenizer_version is None:
        args.tokenizer_version = (load_checkpoint(args.warm_start, "cpu")[1].version
                                  if args.warm_start else TOKENIZER_VERSION)
    result = replay(args.replay, args.transfer, args.workspace_date) if args.replay else run(
        args.out, args.tokenizer_version, args.steps, args.warm_start, args.numeric_copy_weight,
        workspace_date=args.workspace_date, batch_seed=args.batch_seed,
        tokenizer_corpus=args.tokenizer_corpus, vocab_size=args.vocab_size,
    )
    print(json.dumps(result, indent=2))
