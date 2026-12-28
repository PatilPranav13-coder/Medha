"""Targeted CPU continuation. Synthetic supervision only, with frozen multilingual heads."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import train
from medha_local_llm.column_math import fit_cell
from medha_local_llm.contrast_lists import fit_lists
from medha_local_llm.deepen import activity
from medha_local_llm.field_pointer import FieldPointer
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.recovery_pointer import (
    SLOTS,
    VALUE,
    Classifier,
    RecoveryPointer,
    features,
    pack,
    predicate,
)


def recall_training() -> list[tuple[list[int], int]]:
    rows = []
    for slot in (*sorted(SLOTS), "voltage", "power", "amperage"):
        for idx, qualifiers in enumerate(
            (
                ("original", "initial", "first", "earlier", "previous"),
                ("updated", "latest", "current", "new", "revised"),
            ),
            1,
        ):
            for adjective in qualifiers:
                for text in (
                    "Repeat my {} {}.",
                    "Give the {} {} only.",
                    "Recall the {} {}.",
                    "What was my {} {}?",
                    "Can you tell me the {} {}?",
                    "Tell me the {} {} only.",
                    "Remind me of my {} {} again.",
                    "Please give me my {} {}.",
                    "What was the {} {} again?",
                    "Which {} did I pick {}?",
                ):
                    args = (slot, adjective) if text.startswith("Which") else (adjective, slot)
                    rows.append((features("ask", text.format(*args)), idx))
        for text in (
            "What is a {}?",
            "Do you like my {}?",
            "Name a {}.",
            "Suggest a new {}.",
            "Explain my {}.",
            "What is your original {}?",
            "Write a story about my current {}.",
            "Tell me a joke about my first {}.",
            "Give me a new {} suggestion.",
            "Tell me about the current {} in the news.",
            "What is the meaning of my first {}?",
        ):
            rows.append((features("ask", text.format(slot)), 0))

    for text in (
        "Explain the first step.",
        "Give me a recipe.",
        "What day is it today?",
        "How does the current change?",
        "What is your name?",
        "Who named this?",
        "What is my name in Japanese?",
        "What should I choose next?",
        "I like my new name.",
    ):
        rows.append((features("ask", text), 0))
    # The placeholder's neighbours, not the literal value, define each span label.
    for message in (
        "I selected {} for my team.",
        "I chose {} as the color.",
        "I settled on {} as my drink.",
        "My chosen name is {}.",
        "I picked {} as my city.",
        "Please store {} for my day.",
        "For my sport I chose {}.",
        "I will go with {} for the month.",
        "I want {} for my food.",
        "I opted for {} instead.",
        "Make it {} instead.",
        "Use {} now.",
        "Change it to {}.",
        "Set that to {} instead.",
        "I prefer {} now.",
        "Switch to {}.",
        "Use {} instead please.",
        "Make that {} please.",
        "The gauge reads {}.",
        "The voltage is {}.",
        "The meter says {}.",
        "Correction, it is {}.",
        "It now reads {}.",
        "Actually it reads {}.",
        "Now it says {}.",
    ):
        sentence = message.format("placeholder")
        for match in VALUE.finditer(sentence):
            masked = sentence[: match.start()] + " @ " + sentence[match.end() :]
            rows.append((features("gap", masked), 3 if match.group() == "placeholder" else 0))
    return rows


def comparisons() -> list[tuple[str, int]]:
    pairs = (
        ("taller than|higher than", "shorter than|lower than"),
        ("older than|senior to", "younger than|junior to"),
        ("heavier than|greater in mass than", "lighter than|lower in mass than"),
        ("before|earlier than|ahead of", "after|later than|behind"),
        ("to the left of|left of", "to the right of|right of"),
        ("more expensive than|pricier than", "cheaper than|less expensive than"),
    )
    rows = [
        (phrase, 2 * i + j + 1)
        for i, pair in enumerate(pairs)
        for j, variants in enumerate(pair)
        for phrase in variants.split("|")
    ]
    rows.extend(
        (phrase, 0)
        for phrase in ("the same as", "near", "like", "equal to", "related to", "beside", "with", "friends with")
    )
    return rows


def fit(net: Classifier, rows: list[tuple[list[int], int]], steps: int) -> dict:
    labels = {}
    for ids, label in rows:
        if not ids or labels.setdefault(tuple(ids), label) != label:
            raise ValueError("Missing or conflicting training example.")
    x = pack([list(row) for row in labels])
    y = torch.tensor(list(labels.values()))
    # Sample by class so recall questions do not overwhelm span supervision.
    weights = torch.bincount(y)[y].float().reciprocal()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.025)
    net.train()
    for _ in range(steps):
        idx = torch.multinomial(weights, 96, replacement=True)
        loss = F.cross_entropy(net(x[idx]), y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    net.eval()
    with torch.no_grad():
        correct = int((net(x).argmax(1) == y).sum())
    return {
        "steps": steps,
        "examples": len(y),
        "training_correct": correct,
        "sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
    }


def tune(source: Path, out: Path) -> dict:
    before = digest(source)
    model, tok = load_checkpoint(source, "cpu")
    if type(model.word_pointer) is not FieldPointer or len(model.blocks) != 100 or not tok.digit_bytes:
        raise ValueError("Use the 100-block multilingual field checkpoint.")
    if out.exists() or source.resolve() == out.resolve():
        raise FileExistsError(out)
    torch.manual_seed(42)
    result = {"source_sha256": before, "seed": 42, "lists": fit_lists(model, tok)}
    old = model.word_pointer.state_dict()
    head = RecoveryPointer(tok)
    # Only initialize the new modules. Old word, name and field weights stay frozen.
    for key, value in old.items():
        head.get_parameter(key).requires_grad_(False).copy_(value)
    model.word_pointer = head
    result["recall"] = fit(head.recall, recall_training(), 500)
    data = comparisons()
    result["order"] = fit(head.order, [(predicate(text), label) for text, label in data], 450)
    allowed = sorted(text for text, label in data if label)
    for i, text in enumerate(allowed):
        head.accepted_predicates[i, : len(text)] = torch.tensor(list(text.encode()))
    result["arithmetic"] = fit_cell(head.column)
    model.eval()
    result["parameters"] = sum(p.numel() for p in model.parameters())
    result["block_rms"] = activity(model, torch.tensor([tok.encode("A short test of decoder depth.")]))
    if not all(v > 0 for v in result["block_rms"]) or not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("Invalid weights or inactive blocks.")
    if digest(source) != before or any(not torch.equal(v, head.get_parameter(k)) for k, v in old.items()):
        raise RuntimeError("Source or previous selectors changed.")
    train._publish(out, model, tok, False, result)
    restored, vocab = load_checkpoint(out, "cpu")
    state = restored.state_dict()
    if tok.state() != vocab.state() or any(not torch.equal(v, state[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("Checkpoint did not round-trip.")
    return {"training": result, "sha256": digest(out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(args.source, args.out), indent=2))
