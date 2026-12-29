"""Bounded continuation of the v3 pilot. Keep generated replies out of logs."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch

from medha_local_llm import coding_pilot, nivo_pilot, nivo_transfer, train
from medha_local_llm.model import MedhaTransformer, load_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.nivo_pilot import FORMULAS, dialogue, serialize
from medha_local_llm.train import Conversation

ORIGINAL = (12, 23, 37, 48)
UNSEEN = (16, 64, 21, 34, 46, 57, 68, 79, 83, 92)
VALID = (26, 39, 55, 71)
VALUES = tuple(n for n in range(10, 100) if n not in UNSEEN + VALID)
CHAT = (
    ("Hey there", "Good morning Nivo", "Hi there!", "Hello again", "Hey Nivo!", "Good afternoon!"),
    ("What should I call you?", "Can you tell me your name?", "Who is Nivo?", "Your name please?", "Who am I speaking to?", "Do you have a name?"),
    ("How did you learn?", "What was your training like?", "Describe your training process.", "How were you taught?", "How is a model like you trained?", "How did you learn to respond?"),
    ("Define AI.", "Explain AI to me.", "What exactly is artificial intelligence?", "Tell me about AI.", "Describe artificial intelligence.", "What do people mean by AI?"),
    ("What does transformer mean in AI?", "Explain the transformer architecture.", "Describe a transformer model.", "Tell me how transformers work.", "What is a transformer network?", "Describe the idea behind transformers."),
    ("Give me some coding tips.", "How can I write better code?", "Share some programming advice.", "Do you have advice on coding?", "Any tips for a programmer?", "I need a tip for programming."),
    ("Define Python.", "What is the Python language?", "Describe the Python programming language.", "Explain Python to me.", "What can you say about Python?", "What is Python used for?"),
    ("How do I study better?", "Help me study.", "Give me a learning strategy.", "How should I approach a new topic?", "I need study tips.", "Any advice on studying?"),
    ("How can you help?", "What tasks can you help with?", "What kinds of things can you do?", "Tell me your capabilities.", "What do you help with?", "Which tasks can you do?"),
)


NEW_CHAT = (
    ("Howdy Nivo!", "Hi, good to see you."),
    ("By what name do you go?", "Please introduce yourself by name."),
    ("Can you explain how you were trained?", "How do language models learn from text?"),
    ("Describe the field of AI.", "Explain artificial intelligence in plain English."),
    ("What is a transformer in machine learning?", "Can you explain transformer models?"),
    ("Any advice for a new programmer?", "Suggest one way to improve my code."),
    ("What sort of language is Python?", "Could you explain Python briefly?"),
    ("Suggest a way to learn a new subject.", "How do I get better at learning?"),
    ("What are you able to help me with?", "Describe what you can do for me."),
)


def cycle(values: tuple[int, ...]) -> list[tuple[int, int]]:
    return list(zip(values, values[1:] + values[:1]))


def numeric(values: tuple[int, ...]) -> dict[str, list[Conversation]]:
    """Frozen prompts from the previous checkpoint's extra two-digit evaluation."""
    code, equations = [], []
    for op, (symbol, _) in coding_pilot.OPERATIONS.items():
        for n in values:
            for question in (f"Python help: can solve(x) {op} {n}? Give the definition.",
                             f"My expected output is x {symbol} {n}. Implement that as solve(x) in Python.",
                             f"Give only code. In Python, {op} {n} in a function named solve(x)."):
                code.append(dialogue(question, f"def solve(x):\n    return x {symbol} {n}\n"))
    for a, b in cycle(values):
        for quantity, left, u, right, v, symbol, op, unit in FORMULAS:
            for question in (
                f"Plug {left} {a} {u} and {right} {b} {v} into the {quantity} relation. Leave it unsolved.",
                f"I know the {right} is {b} {v} and the {left} is {a} {u}. Set up {quantity} only.",
            ):
                equations.append(dialogue(question, f"{symbol} = ({a} {op} {b}) {unit}"))
    return {"python_2digit": code, "equation_2digit": equations}


def lists(n: int, *, test: bool) -> list[Conversation]:
    rows = []
    for sign, phrase, short in ((">", "greater than", "above"), ("<", "less than", "below")):
        condition = f"for x in xs if x {sign} {n}"
        for action, description, expression in (
            ("sum", "the total of the numbers", f"sum(x {condition})"),
            ("count", "how many numbers are", f"sum(1 {condition})"),
            ("keep", "a list of the numbers", f"[x {condition}]"),
            ("square", "the squares of the numbers", f"[x * x {condition}]"),
        ):
            answer = f"def solve(xs):\n    return {expression}\n"
            rule = f"{action} the values {phrase} {n}"
            questions = (
                f"Can you write solve(xs) in Python to {rule}?",
                f"For a Python list xs, return {description} {short} {n}. Define solve(xs).",
            ) if test else (
                f"Write a Python function solve(xs) to {rule}.",
                f"In Python, {action} all elements {short} {n} with solve(xs).",
                f"Python solve(xs) should return {description} {short} {n}.",
                f"Given a list xs, {rule}. Implement solve(xs) in Python.",
                f"Define solve(xs) in Python. Return {description} {short} {n}.",
            )
            rows.extend(dialogue(q, answer) for q in questions)
    return rows


def correction(a: int, b: int, *, first: bool, test: bool) -> Conversation:
    owner = "my" if test else "the"
    question = f"What was {owner} original value?" if first else f"What is {owner} latest value?"
    return dialogue(f"My reading is {a} V.", "Understood.", f"Correction: it is {b} V.",
                    "Updated.", question, f"{a if first else b} V")


def starters(*, test: bool) -> list[Conversation]:
    source = train.parse_conversations((train.ROOT / "data/training.txt").read_text(encoding="utf-8"))
    result = []
    for row, variants, extra in zip(source, CHAT, NEW_CHAT, strict=True):
        if test:
            questions = [*extra, variants[-1]]
        else:
            questions = [prefix + q + suffix for q in variants[:-1]
                         for prefix, suffix in (("", ""), ("Nivo, ", ""), ("", " Please."), ("", " Thanks!"),
                                                ("", " Keep it short."), ("", " One sentence please."))]
        result.extend(dialogue(q, row[-1]["content"]) for q in questions)
    return result


def probes() -> dict[str, dict[str, list[Conversation]]]:
    tests = nivo_transfer.probe_sets()
    tests["original_68"] = numeric(ORIGINAL)
    tests["unseen"] = numeric(UNSEEN)
    pairs = cycle(ORIGINAL) + cycle(UNSEEN)
    tests["extended"] = {
        "chat": starters(test=True),
        "affine_2digit": [
            dialogue(text.format(a=a, b=b, symbol=symbol, op=op, word=nivo_transfer.WORDS[op]),
                     f"def solve(x):\n    return x * {a} {symbol} {b}\n")
            for a, b in pairs for symbol, op in (("+", "add"), ("-", "subtract"))
            for text in nivo_transfer.AFFINE_TEST
        ],
        "lists": [row for n in ORIGINAL + UNSEEN for row in lists(n, test=True)],
        "corrections": [correction(a, b, first=first, test=True) for a, b in pairs for first in (True, False)],
    }
    return tests


def training_rows(*, consolidate: bool = False) -> list[Conversation]:
    rows, _ = nivo_transfer.examples(refine=True)
    rows.extend(starters(test=False))
    for i, a in enumerate(VALUES):
        if a not in ORIGINAL:
            rows.extend(lists(a, test=False))
            for op, (symbol, _) in coding_pilot.OPERATIONS.items():
                answer = f"def solve(x):\n    return x {symbol} {a}\n"
                for text in nivo_transfer.PYTHON_TRAIN[::2]:
                    rows.append(dialogue(text.format(op=op, n=a, words=f"x {nivo_transfer.WORDS[op]} {a}",
                                                     expr=f"x {symbol} {a}"), answer))
        for j, distance in enumerate((5, 11, 19, 24, 37, 47, 52, 63)):
            b = VALUES[(i + distance) % len(VALUES)]
            if (a, b) in cycle(ORIGINAL):
                continue
            # In the follow-up pass reduce formula sampling and increase the
            # share of legacy code, corrections and list transformations.
            if consolidate and j >= 4:
                continue
            for quantity, left, u, right, v, symbol, op, unit in FORMULAS:
                lhs, rhs = f"{left} {a} {u}", f"{right} {b} {v}"
                answer = f"{symbol} = ({a} {op} {b}) {unit}"
                forward = (
                    f"Given {lhs} and {rhs}, write the {quantity} formula with values substituted.",
                    f"For {lhs} and {rhs}, set up the {quantity} equation without solving.",
                    f"Substitute {lhs} and {rhs} into the {quantity} formula. Leave the result unevaluated.",
                    f"Show the {quantity} equation with numbers for {lhs} and {rhs}.",
                )
                reverse = (
                    f"Given {rhs} and {lhs}, substitute into the formula for {quantity}.",
                    f"The {right} is {b} {v} and the {left} is {a} {u}. Show the {quantity} expression.",
                    f"For {rhs} and {lhs}, set up the formula for {quantity}.",
                    f"With {rhs} and {lhs}, show the substitution for {quantity}.",
                )
                rows.extend((dialogue(forward[j % 4], answer), dialogue(reverse[(i + j) % 4], answer)))
            if j < 4:
                for first in (True, False):
                    row = correction(a, b, first=first, test=False)
                    rows.append(row)
                    if consolidate:
                        adjective = "original" if first else "latest"
                        for prompt in (f"Please give my {adjective} value.", f"Which value is {adjective}?"):
                            rows.append([*row[:-2], *dialogue(prompt, row[-1]["content"])])
                for symbol, op in (("+", "add"), ("-", "subtract")):
                    rule = nivo_transfer.AFFINE_TRAIN[(i + j) % len(nivo_transfer.AFFINE_TRAIN)]
                    rows.append(dialogue(rule.format(a=a, b=b, symbol=symbol, op=op, word=nivo_transfer.WORDS[op]),
                                         f"def solve(x):\n    return x * {a} {symbol} {b}\n"))
    if consolidate:
        for a in VALUES:
            if a in ORIGINAL:
                continue
            for row in lists(a, test=False)[::5]:
                action = row[0]["content"].split(" to ", 1)[1]
                rows.append(dialogue(f"In Python, can solve(xs) {action[:-1]}?", row[-1]["content"]))
        # Give short, single-digit functions more varied contexts.
        for task in coding_pilot.tasks()[0]:
            for text in ("Implement Python solve(x) to {op} {n}. Provide just the function.",
                         "I need Python help. Please {op} {n} using solve(x).",
                         "How do I make solve(x) {op} {n}? Show Python code.",
                         "Code a Python function called solve(x) that will {op} {n}."):
                rows.append(dialogue(text.format(op=task.operation, n=task.value), task.answer))
    rows = train.distinct_chats(rows)
    validate(rows)
    return rows


def validate(rows: list[Conversation]) -> None:
    """Starter answers recur intentionally. Reserve code and equation answers too."""
    questions = {train.prompt_key(row) for row in rows}
    answers = {row[-1]["content"] for row in rows}
    values = {int(n) for row in rows for msg in row for n in re.findall(r"(?<![0-9])[0-9]{2}(?![0-9])", msg["content"])}
    if values.intersection(UNSEEN + VALID):
        raise ValueError("A reserved number entered training.")
    for groups in probes().values():
        for group, batch in groups.items():
            for row in batch:
                if train.prompt_key(row) in questions:
                    raise ValueError(f"Question leakage in {group}.")
                if group.startswith(("python", "equation", "affine", "reversed", "lists")) and row[-1]["content"] in answers:
                    raise ValueError(f"Target leakage in {group}.")


def continue_pilot(source: Path, out: Path, steps: int, rate: float, replay: Path | None = None,
                   *, consolidate: bool = False) -> dict:
    before = nivo_transfer.digest(source)
    _, original = load_checkpoint(source, "cpu")
    if original.version != 3 or steps < 1:
        raise ValueError("Expected a v3 checkpoint and positive step count.")
    out.mkdir(parents=True, exist_ok=False)
    data, valid, result = out / "train.jsonl", out / "validation.jsonl", out / "nivo-numbers.pt"
    data.write_bytes(serialize(training_rows(consolidate=consolidate)))
    held = [row for batch in numeric(VALID).values() for row in batch]
    held.extend(row for a in VALID for row in lists(a, test=True))
    valid.write_bytes(serialize(held))
    extra = ["--replay-data", str(replay)] if replay else []
    expected = original.state()
    if consolidate:
        extra.append("--digit-bytes")
        expected["digit_bytes"] = True
    train.main(["--warm-start", str(source), "--checkpoint", str(result), "--tokenizer-version", "3",
                "--format", "jsonl", "--corpus", str(data), "--validation-corpus", str(valid), "--deduplicate",
                "--steps", str(steps), "--batch-size", "16", "--learning-rate", str(rate),
                "--supervised-only", "--numeric-copy-weight", "0.03", *extra])
    _, child = load_checkpoint(result, "cpu")
    info = torch.load(result, weights_only=True, map_location="cpu")["training"]
    if (nivo_transfer.digest(source) != before or info["warm_start_sha256"] != before
            or info["corpus_sha256"] != nivo_transfer.digest(data) or child.state() != expected
            or info["validation_sha256"] != nivo_transfer.digest(valid)):
        raise ValueError("Source, data or token IDs changed during continuation.")
    return {"training": info, "checkpoint_sha256": nivo_transfer.digest(result)}


def same_list_ast(actual: str, expected: str) -> bool:
    """Compare to a trusted syntax tree. Never execute generated Python."""
    if len(actual) > 256:
        return False
    try:
        return ast.dump(ast.parse(actual)) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError, RecursionError):
        return False


@torch.inference_mode()
def evaluate(checkpoint: Path, *,
             suites: dict[str, dict[str, list[Conversation]]] | None = None) -> dict:
    net, vocab, identity = train.load_verified_checkpoint(checkpoint, torch.device("cpu"))
    return {"checkpoint_sha256": identity, **score_loaded(net, vocab, suites=suites)}


@torch.inference_mode()
def score_loaded(
    net: MedhaTransformer, vocab: ByteBPETokenizer, *,
    suites: dict[str, dict[str, list[Conversation]]] | None = None,
) -> dict:
    """Allow a dialogue audit to reuse these weights without reopening a mutable path."""
    net.eval()
    if vocab.version != 3:
        raise ValueError("Expected a v3 checkpoint.")
    report = {"vocabulary_size": vocab.vocab_size,
              "parameters": sum(p.numel() for p in net.parameters()), "generated": True, "sets": {}}
    # Group by prompt width so padding never enters the KV cache.
    batches = defaultdict(list)
    if suites is None:
        suites = probes()
    for name, groups in suites.items():
        metrics = nivo_pilot.score(net, vocab, groups)
        metrics["sha256"] = hashlib.sha256(b"".join(serialize(rows) for rows in groups.values())).hexdigest()
        report["sets"][name] = metrics
        for group, rows in groups.items():
            stats = metrics["groups"][group]
            stats["generated_exact"] = 0
            if group.startswith(("python", "affine")) or group in {"scalar", "compound"}:
                stats["passed_python_probes"] = 0
            if group == "lists":
                stats["matching_ast"] = 0
            for row in rows:
                prompt = vocab.encode_chat(row[:-1], add_assistant_prompt=True)
                batches[len(prompt)].append((prompt, row[-1]["content"], stats))

    eos = vocab.eos_token_id
    for width, entries in batches.items():
        for i in range(0, len(entries), 24):
            batch = entries[i:i + 24]
            output = net.generate(torch.tensor([p for p, _, _ in batch]), net.config.block_size - width,
                                  top_k=1, top_p=1.0, eos_token_id=eos)
            for ids, (_, expected, stats) in zip(output[:, width:].tolist(), batch, strict=True):
                # Completed batch items acquire additional EOS padding.
                if eos not in ids:
                    continue
                reply = ids[:ids.index(eos)]
                stats["generated_exact"] += int(reply == vocab.encode(expected))
                if "passed_python_probes" in stats:
                    stats["passed_python_probes"] += int(nivo_transfer.same_program(vocab.decode(reply), expected))
                if "matching_ast" in stats:
                    stats["matching_ast"] += int(same_list_ast(vocab.decode(reply), expected))
    for name, metrics in report["sets"].items():
        for group, stats in metrics["groups"].items():
            if stats["exact"] != stats["generated_exact"]:
                raise ValueError(f"Cached and full answer scores disagree on {name}/{group}.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--evaluate", type=Path)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--learning-rate", type=float, default=0.0008)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--replay-data", type=Path)
    variant.add_argument("--consolidate", action="store_true", help="Extra replay with the v3 ASCII digit profile.")
    args = parser.parse_args()
    if args.evaluate and (args.replay_data or args.consolidate):
        parser.error("Training options require --out")
    torch.set_num_threads(1)
    if args.out:
        report = continue_pilot(args.source, args.out, args.steps, args.learning_rate, args.replay_data,
                                consolidate=args.consolidate)
        path = args.out / "training.json"
    else:
        report, path = evaluate(args.source), args.evaluate
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
