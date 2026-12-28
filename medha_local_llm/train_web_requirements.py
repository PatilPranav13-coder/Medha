"""Fine-tune a Nivaru coding pilot on original web requirements, entirely offline."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random

import torch

from . import coding_pilot
from .model import load_checkpoint
from .web_evaluation import TRANSFER
from .web_requirements import FORMAT, TAGS, WebRequirements, expand, encode, pilot_config, scores, words

# The final word of each short training span is the supervised tag location.
PHRASES = {
    "accounts": (
        "login",
        "authentication",
        "registration",
        "user registration",
        "signup",
        "accounts",
        "sign in",
        "log in",
        "passwords",
    ),
    "storage": ("database", "persistence", "storage", "SQLite", "durable records", "persist data", "saved records"),
    "search": ("search", "text search", "keyword lookup", "find results", "searching", "searchable"),
    "filters": ("filters", "filter", "filtering", "category filters", "price filters"),
    "dashboard": ("dashboard", "dashboards", "overview panel", "control panel", "analytics overview"),
    "projects": ("projects", "project management", "project tracking", "project groups", "project boards"),
    "tasks": ("tasks", "task creation", "task management", "task lists", "task tracking", "todos", "assignments"),
    "editing": ("editing", "edit", "updates", "update", "editable", "modify", "revisions"),
    "responsive": ("responsive", "mobile friendly", "adaptive", "mobile layouts", "small screens", "phone support"),
    "api": ("API", "REST", "endpoints", "JSON routes", "web services", "HTTP interface"),
}
INTRO = (
    "Make a site with",
    "Our team wants",
    "Design an app for",
    "Please add",
    "We want a directory with",
    "This portal needs",
    "Implement a browser tool for",
    "Build a catalog including",
)
NEUTRAL = (
    "a clear layout",
    "a map",
    "pages",
    "navigation",
    "a calendar",
    "a photo gallery",
    "a landing page",
    "a menu",
    "links",
    "an interactive interface",
    "news",
    "a timeline",
    "a library",
    "a backend",
    "management",
    "a product list",
    "a web application",
)
SEED = 1907
STEPS = 1500


def corpus() -> tuple[list[tuple[list[str], list[int]]], list[tuple[str, list[str]]]]:
    rng = random.Random(SEED)
    pairs = list(combinations(TAGS[1:], 2))
    rng.shuffle(pairs)
    reserved = set(pairs[:9])
    rows = []
    for _ in range(5500):
        allowed = []
        target = rng.randint(0, 7)
        for tag in rng.sample(TAGS[1:], len(TAGS) - 1):
            if len(allowed) < target and all(
                tuple(sorted((tag, other), key=TAGS.index)) not in reserved for other in allowed
            ):
                allowed.append(tag)
        segments = [(rng.choice(PHRASES[tag]), tag) for tag in allowed]
        for _ in range(rng.randint(0, 2)):
            excluded = [k for k in PHRASES if k not in allowed]
            negative = rng.choice(("no ", "without ", "omit ", "exclude ")) + rng.choice(PHRASES[rng.choice(excluded)])
            if rng.random() < 0.3:
                negative += " or " + rng.choice(PHRASES[rng.choice(excluded)])
            segments.append((negative, "other"))
        segments.extend((rng.choice(NEUTRAL), "other") for _ in range(rng.randint(1, 3)))
        rng.shuffle(segments)
        parts = words(rng.choice(INTRO)) if rng.random() < 0.7 else []
        labels = [0] * len(parts)
        for phrase, name in segments:
            prefix = rng.choice(("and ", "with ", "plus ", "a ", "the ", "include ", "", "", "")) if parts else ""
            chunk = words(prefix + phrase)
            parts.extend(chunk)
            labels.extend([0] * (len(chunk) - 1) + [TAGS.index(name)])
        rows.append((parts, labels))
    unique = {tuple(parts): (parts, labels) for parts, labels in rows}
    rows = list(unique.values())
    # Positive pairs in this development set never occur together as training targets.
    panel = []
    for a, b in sorted(reserved):
        for left, right in zip(PHRASES[a], PHRASES[b]):
            panel.append((f"Can visitors use {left} together with {right} on this website?", [a, b]))
            panel.append((f"For our public portal include {right} as well as {left}.", [a, b]))
    return rows, panel


def evaluate(planner: WebRequirements, cases: list[tuple[str, list[str]]]) -> dict:
    results = []
    for brief, expected in cases:
        # A separate phrase-matching control reveals how much the panel rewards
        # literal recognition. Never feed these labels to the trained model.
        normalized = " " + " ".join(words(brief)) + " "
        literal = {key for key, terms in PHRASES.items() if any(f" {term.casefold()} " in normalized for term in terms)}
        predicted, _ = planner.predict(brief, 10_000)
        results.append(
            {
                "expected": expected,
                "predicted": predicted,
                "brief_sha256": hashlib.sha256(brief.encode()).hexdigest(),
                "exact": set(predicted) == set(expected),
                "literal_exact": literal == set(expected),
            }
        )
    return {
        "exact": sum(row["exact"] for row in results),
        "literal_exact": sum(row["literal_exact"] for row in results),
        "total": len(results),
        "cases": results,
    }


def train(out: Path, base: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if base is None:
        # Rebuild the existing native pilot from original fixtures. No registry, remote data or API.
        coding_pilot.run_pilot(out / "base", {"catalogue_rows_used_for_training": 0}, 1800, True)
        base = out / "base" / "coding-pilot.pt"
    model, tokenizer = load_checkpoint(base, "cpu")
    if model.config != pilot_config():
        raise ValueError("Use the Nivaru native coding pilot.")
    torch.manual_seed(SEED)
    rows, panel = corpus()
    trained_inputs = {tuple(tokens) for tokens, _ in rows}
    if any(tuple(words(brief)) in trained_inputs for brief, _ in panel + TRANSFER):
        raise ValueError("Evaluation brief found in training data.")
    parent = hashlib.sha256(base.read_bytes()).hexdigest()
    lexicon = sorted({word for parts, _ in rows for word in parts})
    model = expand(model, tokenizer, lexicon)
    before = evaluate(WebRequirements(model, lexicon, parent), panel)
    width = max(len(parts) for parts, _ in rows)
    x = torch.tensor([encode(lexicon, parts) + [0] * (width - len(parts)) for parts, _ in rows])
    labels = torch.tensor([targets + [-100] * (width - len(targets)) for _, targets in rows])
    weights = labels[labels >= 0].bincount().float().rsqrt()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.train()
    # Keep negation, conjunctions and disambiguating phrase prefixes during augmentation.
    signals = {"no", "without", "omit", "exclude", "or"}
    for aliases in PHRASES.values():
        for phrase in aliases:
            signals.update(words(phrase)[:-1])
    fixed = torch.tensor([w in signals for w in lexicon])
    protect = torch.cat((torch.zeros(tokenizer.vocab_size, dtype=torch.bool), fixed))[x]
    for step in range(STEPS):
        idx = torch.randint(len(rows), (32,))
        optimizer.zero_grad(set_to_none=True)
        # Mask non-label words to exercise unseen terms without reading evaluation text.
        mask = (labels[idx] == 0) & ~protect[idx] & (torch.rand_like(x[idx], dtype=torch.float32) < 0.15)
        logits = scores(model, x[idx].masked_fill(mask, 0))
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels[idx], weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0:
            print(step, float(loss.detach()), flush=True)
    path = out / "web-requirements.pt"
    metadata = {
        "format": FORMAT,
        "tags": TAGS,
        "parent_sha256": parent,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": SEED,
        "steps": STEPS,
        "torch_version": str(torch.__version__),
        "production_promotion_eligible": False,
        "training_briefs": len(rows),
        "tag_counts": dict(Counter(TAGS[i] for _, tags in rows for i in tags)),
        "training_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
    }
    torch.save({**metadata, "model": model.state_dict(), "lexicon": lexicon}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    restored = WebRequirements.load(path, digest)
    report = {
        **metadata,
        "checkpoint_sha256": digest,
        "before": before,
        "after": evaluate(restored, panel),
        "transfer": evaluate(restored, TRANSFER),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Trusted local coding pilot checkpoint.")
    args = parser.parse_args()
    result = train(args.out, args.base)
    for split in ("before", "after", "transfer"):
        print(split, result[split]["exact"], "/", result[split]["total"], "literal", result[split]["literal_exact"])
    print("SHA-256", result["checkpoint_sha256"])
