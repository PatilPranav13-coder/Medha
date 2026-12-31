"""Train a compact generative writer, intent reader and conditional landscape module."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .model import load_checkpoint
from .nivo_transfer import digest
from .retain_data import flatten, practice
from .studio_art_training import fit_landscape
from .studio_data import DIALOGUES, PICTURES, PROGRAMS
from .studio_image import SCENES
from .studio_model import END, FORMAT, LIMIT, MODES, PARENT, START, Studio, load_studio, words

Example = tuple[str, str, int]


def pieces(s: str) -> list[str]:
    result = re.findall(r"[A-Za-z]+|[0-9]+| +|.", s, re.S)
    assert "".join(result) == s
    return result


def curriculum() -> tuple[list[str], dict[int, str], list[Example], list[Example]]:
    labels = ["pass"]
    targets = {}
    train = []
    validation = []
    for mode, group, prefixes in (
        (
            "code",
            PROGRAMS,
            ("", "Write Python to ", "In JavaScript please ", "Give me a function to ", "Can you code a program to "),
        ),
        ("chat", DIALOGUES, ("", "Hey, ", "I need help. ", "To be honest, ", "Hi there, ")),
        (
            "image",
            [(p, "", "") for p in PICTURES],
            ("", "Please draw ", "Make a picture of ", "Generate a sunset image of ", "Illustrate the "),
        ),
    ):
        for i, (paraphrases, a, b) in enumerate(group):
            idx = len(labels)
            labels.append(mode + "/" + (SCENES[i] if mode == "image" else str(i)))
            if a:
                targets[2 * idx] = a
                targets[2 * idx + 1] = b
            variants = paraphrases.split("|")
            for prefix in prefixes:
                for phrase in variants[:-1]:
                    train.append((mode, prefix + phrase, idx))
            validation.append((mode, variants[-1], idx))
    # Mix neutral request frames and study instructions independently
    # of the target. The document format never determines its topic.
    for i, (text, _, _) in enumerate(DIALOGUES):
        starters = (
            ("Could you explain ", "Tell me about ", "Give me a short guide on ", "Teach me ", "Write notes about ")
            if i >= 9
            else ("Well, ", "Right now ", "Honestly, ")
        )
        for prefix in starters:
            train.extend(("chat", prefix + q, 1 + len(PROGRAMS) + i) for q in text.split("|")[:-1])
    for i, (text, _, _) in enumerate(PROGRAMS):
        for prefix in ("Implement a routine that will ", "I need a function for ", "How do I ", "Please help me "):
            train.extend(("code", prefix + q, 1 + i) for q in text.split("|")[:-1])
    # Preserve earlier requests using only the training partition.
    groups, legacy, _ = practice()
    negatives = set()
    for row in flatten(groups) + flatten(legacy):
        for turn in row:
            if turn["role"] == "user":
                negatives.add(turn["content"])
    for s in sorted(negatives):
        if len(words(s)) <= 40:
            train.append(("chat", s, 0))
    for mode, lines in (
        (
            "chat",
            "Tell me about|Please explain|Teach me|How do I|Give me a short guide|Good morning|this is great|I have a new name|What should I do|Who are you|hello|how are you|what can you do|tell me a joke|I have a question|what time is it|tell me about cats|I love coffee|what is the capital of France|thanks for your help|I like my new job|what is my name|I prefer blue|what is the voltage",
        ),
        (
            "code",
            "delete a file|make a game|read a CSV|implement quicksort|save a file|build a full website|sort an array|reverse a list|solve quadratic equations|parse an input|find a maximum|make a function|make a server|calculate a sum|write hello world|show a loop|convert units|train a model",
        ),
        (
            "image",
            "people|dog|cat|car|robot|train|portrait|person|animals|spaceship|castle|flower|city|castle at sunset|tree at night|cartoon|face|bird|logo|airplane|photo|castle by a river",
        ),
    ):
        for phrase in lines.split("|"):
            for prefix in ("", "please ", "I want to "):
                train.append((mode, prefix + phrase, 0))
    # Additional training paraphrases cover both short and informal requests.
    extra = {
        1: "remove all duplicates|unique values|keep only distinct items|remove repeats from an array",
        7: "get the mean|mean of numbers|arithmetic average",
        12: "search by halving|find a key by binary search|binary search|implement binary search on a sorted list",
        18: "I get distracted easily|I need to focus|My focus keeps drifting|I lack concentration",
        21: "Help with debugging|Can you help me debug|I have a program that crashes|My software keeps crashing",
        13: "interview tomorrow|I have an interview|I worry about interviews|interview nerves",
        14: "I'm overloaded|way too much on my plate|I'm drowning in work|I'm feeling overwhelmed",
        16: "lonely|I am feeling lonely|I'm so lonely|feeling alone",
        17: "I feel I have failed|I think I failed|I'm upset about failing my exam",
        19: "I want to study Python|teach me Python|start coding in Python|Python beginner",
        20: "study schedule|exam preparation|help with my studies|how to revise for an exam",
        22: "binary search tutorial|explain binary search to me",
    }
    for label, strings in extra.items():
        mode = labels[label].split("/")[0]
        for prefix in ("", "Please help, ", "Hi, "):
            train.extend((mode, prefix + s, label) for s in strings.split("|"))
    # Rehearse the same subjects at different times of day.
    for i, alternates in enumerate(PICTURES):
        for scene in alternates.split("|")[:-1]:
            for style in ("dawn", "sunny", "night", "sunset"):
                train.append(("image", f"An illustration of {scene} at {style}", len(labels) - 3 + i))
    keys = {(m, tuple(words(t))) for m, t, _ in validation}
    train = [(m, t, k) for m, t, k in train if (m, tuple(words(t))) not in keys]
    train = list(dict.fromkeys(train))
    return labels, targets, train, validation


def fit_reader(net: Studio, rows: list[Example], valid: list[Example]) -> dict:
    reader = net.reader

    def batch(data):
        return pad_sequence([torch.tensor(reader.ids(m, t)) for m, t, _ in data], batch_first=True), torch.tensor(
            [k for _, _, k in data]
        )

    x, y = batch(rows)
    # Presentation choices and unknown words are removed by the reader.
    # Exclude validation phrases that collapse to any training input.
    keys = {tuple(reader.ids(m, t)) for m, t, _ in rows}
    valid = [(m, t, k) for m, t, k in valid if tuple(reader.ids(m, t)) not in keys]
    if not valid:
        raise ValueError("No distinct validation inputs.")
    vx, vy = batch(valid)
    weights = torch.bincount(y)[y].float().reciprocal()
    weights[y == 0] *= 7
    opt = torch.optim.AdamW(
        [
            {"params": reader.blocks.parameters(), "lr": 0.0015},
            {"params": reader.tokens.parameters(), "lr": 0.009},
            {"params": reader.output.parameters(), "lr": 0.009},
        ]
    )
    best = None
    reader.train()
    for step in range(1, 451):
        idx = torch.multinomial(weights, 48, replacement=True)
        a = x[idx]
        a = a[:, : int(a.ne(0).sum(1).max())]
        loss = F.cross_entropy(reader(a), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            reader.eval()
            with torch.no_grad():
                scores = reader(vx)
                p, k = scores.softmax(-1).max(1)
                rank = (int(((p >= 0.93) & (k == vy)).sum()), -float(F.cross_entropy(scores, vy)))
                if best is None or rank > best[0]:
                    best = rank, step, {k: v.clone() for k, v in reader.state_dict().items()}
            reader.train()
    reader.load_state_dict(best[2])
    reader.eval()
    return dict(
        steps=450, selected=best[1], validation_total=len(valid), validation_accepted=best[0][0], examples=len(rows)
    )


def fit_writer(net: Studio, targets: dict[int, str]) -> dict:
    writer = net.writer
    ids = {piece: i for i, piece in enumerate(writer.pieces)}
    tokens = pad_sequence(
        [torch.tensor([START, *[ids[t] for t in pieces(s)], END]) for s in targets.values()], batch_first=True
    )
    if tokens.shape[1] > LIMIT:
        raise ValueError("Long target")
    topics = torch.tensor(list(targets))
    opt = torch.optim.AdamW(writer.parameters(), lr=0.011)
    writer.train()
    for step in range(1, 601):
        batch = torch.randperm(len(topics))[:22]
        t = tokens[batch]
        t = t[:, : int(t.ne(0).sum(1).max())]
        output = writer(topics[batch], t[:, :-1])
        loss = F.cross_entropy(output.transpose(1, 2), t[:, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            with torch.no_grad():
                logits = writer(topics, tokens[:, :-1])
                p, k = logits.softmax(-1).max(-1)
                right = ((p >= 0.8) & (k == tokens[:, 1:])) | (tokens[:, 1:] == 0)
                if bool(right.all()):
                    break
            if step in (200, 400):
                for g in opt.param_groups:
                    g["lr"] *= 0.45
    writer.eval()
    matched = sum(writer.decode(k // 2, k % 2) == v for k, v in targets.items())
    print("Writer", step, matched, len(targets), file=sys.stderr, flush=True)
    if matched != len(targets):
        raise RuntimeError("Writer failed autoregressive training recall.")
    return dict(steps=step, training_exact=matched, total=len(targets))


def tune(parent: Path, out: Path) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if digest(parent) != PARENT:
        raise ValueError("Expected the Phase 1 checkpoint.")
    base, _ = load_checkpoint(parent, "cpu")
    base.eval().requires_grad_(False)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    labels, targets, train, valid = curriculum()
    terms = ["<" + m + ">" for m in MODES] + sorted({w for _, text, _ in train for w in words(text)})
    vocab = ["", "", ""] + sorted({p for s in targets.values() for p in pieces(s)})
    report = dict(
        parent=PARENT, rows_sha256=hashlib.sha256(json.dumps([train, valid, targets]).encode()).hexdigest(), seed=884
    )
    torch.manual_seed(884)
    net = Studio(base, terms, vocab, labels).requires_grad_(True)
    report["reader"] = fit_reader(net, train, valid)
    report["writer"] = fit_writer(net, targets)
    torch.manual_seed(880)
    net.art = type(net.art)()
    report["landscapes"] = fit_landscape(net.art)
    if sum(report["landscapes"]["after"]) < 22800:
        raise RuntimeError("Landscape validation below 95 percent.")
    if digest(parent) != PARENT or any(not torch.equal(v, before[k]) for k, v in base.state_dict().items()):
        raise RuntimeError("Base checkpoint changed.")
    for block, old in zip(net.reader.blocks, base.blocks[-2:], strict=True):
        if any(torch.equal(v, w) for v, w in zip(block.parameters(), old.parameters(), strict=True)):
            raise RuntimeError("Incomplete reader training.")
    report.update(frozen_tensors=len(before), new_parameters=sum(p.numel() for p in net.parameters()))
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        path = Path(folder) / "studio.pt"
        torch.save(
            dict(format=FORMAT, parent=PARENT, terms=terms, pieces=vocab, topics=labels, state=net.state_dict()), path
        )
        restored = load_studio(path, parent, base)
        if any(not torch.equal(v, restored.state_dict()[k]) for k, v in net.state_dict().items()):
            raise RuntimeError("Reload mismatch.")
        os.link(path, out)
    return dict(training=report, sha256=digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(a.parent, a.out), indent=2))
