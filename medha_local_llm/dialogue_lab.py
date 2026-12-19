"""Small native decoder experiment. Original sensor records only, no live retrieval."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import random

import torch

from .model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from .tokenizer import ByteBPETokenizer

SEED = 837
SENSORS = ("amber", "blue", "coral", "green", "silver", "violet")
VALUES = tuple(str(n) for n in range(12, 36))
UNKNOWN = "The sources do not report that value."


@dataclass(frozen=True)
class Scenario:
    kind: str
    turns: tuple[tuple[str, str], ...]
    # The same pair of readings stays on one side of the split for all tasks.
    pair: tuple[str, str]


def cases(*, reserve_readings: bool = False) -> tuple[list[Scenario], list[Scenario]]:
    rng = random.Random(SEED)
    train, test = [], []

    def allowed(index: int, held_out: bool) -> list[str]:
        return [name for k, name in enumerate(SENSORS) if ((k-index) % 3 == 0) == held_out]

    for i, a in enumerate(VALUES):
        for j, b in enumerate(VALUES):
            if i == j:
                continue
            hold = (i + j) % 7 == 0
            pair = (a, b) if i < j else (b, a)
            destination = test if hold else train
            for _ in range(1 if hold else 3):
                if reserve_readings:
                    # A value pair alone cannot protect the single-source protocol.
                    # Reserve two sensor identities per value across both positions.
                    x = rng.choice(allowed(i, hold))
                    y = rng.choice([name for name in allowed(j, hold) if name != x])
                    z = rng.choice([name for name in SENSORS if name not in (x, y)])
                else:
                    x, y, z = rng.sample(SENSORS, 3)
                change = rng.choice((True, False))
                # Corrections also bind x to b. Keep that association on its
                # assigned side of the split, even without a source marker.
                if reserve_readings and x not in allowed(j, hold):
                    change = False
                verb = rng.choice(("recorded", "measured"))
                first = f"The {x} sensor {verb} {a} V."
                update = f"Correction: the {x} sensor {verb} {b} V." if change else f"The {y} sensor {verb} {b} V."
                question = rng.choice((f"What did the {x} sensor measure?", f"Recall the {x} reading."))
                turns = ((first, "I noted the reading."), (update, "I updated the reading." if change else "I noted the reading."),
                         (question, f"The {x} reading is {b if change else a} V."))
                destination.append(Scenario("correction" if change else "recall", turns, pair))
                for index, target in enumerate((x, y, z)):
                    prompt = (f"[1] The {x} sensor {verb} {a} V. [2] The {y} sensor {verb} {b} V. "
                              f"Report the {target} reading with its source.")
                    answer = UNKNOWN if index == 2 else f"{(a, b)[index]} V [{index + 1}]."
                    destination.append(Scenario(("source_1", "source_2", "missing")[index], ((prompt, answer),), pair))
    return train, test


def examples(items: list[Scenario]) -> list[tuple[list[dict[str, str]], str]]:
    rows = []
    for item in items:
        messages = []
        for question, answer in item.turns:
            messages.append({"role": "user", "content": question})
            rows.append((messages.copy(), answer))
            messages.append({"role": "assistant", "content": answer})
    return rows


def batch(codec: ByteBPETokenizer, items: list[Scenario]) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for messages, answer in examples(items):
        prompt = codec.encode_chat(messages, add_assistant_prompt=True)
        response = codec.encode(answer) + [codec.eos_token_id]
        xs.append(prompt + response[:-1])
        ys.append([-100] * (len(prompt) - 1) + response)
    size = max(map(len, xs))
    return (torch.tensor([x + [codec.pad_token_id] * (size - len(x)) for x in xs]),
            torch.tensor([y + [-100] * (size - len(y)) for y in ys]))


@torch.inference_mode()
def answer_batch(model: MedhaTransformer, codec: ByteBPETokenizer,
                 chats: list[list[dict[str, str]]], limit: int = 24) -> list[str | None]:
    """Keep every failure in the denominator. Never fill history with a reference answer."""
    groups: dict[int, list[tuple[int, list[int]]]] = {}
    answers: list[str | None] = [None] * len(chats)
    for i, chat in enumerate(chats):
        ids = codec.encode_chat(chat, add_assistant_prompt=True)
        if len(ids) + limit <= model.config.block_size:
            groups.setdefault(len(ids), []).append((i, ids))
    for width, rows in groups.items():
        for n in range(0, len(rows), 64):
            group = rows[n:n+64]
            tokens = torch.tensor([ids for _, ids in group])
            outputs = model.generate(tokens, limit, top_k=1, temperature=1., eos_token_id=codec.eos_token_id)
            for (i, _), seq in zip(group, outputs[:, width:].tolist(), strict=True):
                if codec.eos_token_id in seq:
                    answers[i] = codec.decode(seq[:seq.index(codec.eos_token_id)]).strip()
    return answers


def split_sources(prompt: str) -> list[str]:
    """Split the two numbered records in the synthetic question-first format."""
    query, start, records = prompt.partition(" [1] ")
    first, next_marker, second = records.partition(" [2] ")
    if start and next_marker:
        return [query + start + first, query + next_marker + second]
    return [prompt]


def individual_training(items: list[Scenario]) -> list[Scenario]:
    """Supervise each record separately, including negatives where a different source answers."""
    output = []
    for item in items:
        prompt, answer = item.turns[0]
        pieces = split_sources(prompt)
        if len(pieces) == 1:
            output.append(item)
            continue
        for n, part in enumerate(pieces, 1):
            target = answer if f"[{n}]" in answer else UNKNOWN
            output.append(Scenario("single", ((part, target),), item.pair))
    return output


def answer_individually(model: MedhaTransformer, codec: ByteBPETokenizer,
                        chats: list[list[dict[str, str]]]) -> list[str | None]:
    """Run the same decoder per passage. Conflicts and unfinished turns fail closed."""
    expanded, spans = [], []
    for chat in chats:
        start = len(expanded)
        for part in split_sources(chat[-1]["content"]):
            expanded.append([*chat[:-1], {"role": "user", "content": part}])
        spans.append((start, len(expanded)))
    generated = answer_batch(model, codec, expanded)
    results = []
    for start, end in spans:
        answers = generated[start:end]
        candidates = [a for a in answers if a != UNKNOWN]
        if len(candidates) > 1 or None in answers:
            results.append(None)
        else:
            results.append(candidates[0] if candidates else UNKNOWN)
    return results


def evaluate(model: MedhaTransformer, codec: ByteBPETokenizer, items: list[Scenario],
             *, individual: bool = False) -> dict:
    chats = [[] for _ in items]
    success = [True] * len(items)
    missing = 0
    for turn in range(max(len(item.turns) for item in items)):
        rows = [i for i, item in enumerate(items) if len(item.turns) > turn]
        for i in rows:
            chats[i].append({"role": "user", "content": items[i].turns[turn][0]})
        generate = answer_individually if individual else answer_batch
        generated = generate(model, codec, [chats[i] for i in rows])
        for i, answer in zip(rows, generated, strict=True):
            success[i] &= answer == items[i].turns[turn][1]
            missing += int(answer is None)
            chats[i].append({"role": "assistant", "content": answer or ""})
    scores = {}
    for kind in sorted({item.kind for item in items}):
        matches = [ok for item, ok in zip(items, success) if item.kind == kind]
        scores[kind] = {"passed": sum(matches), "total": len(matches)}
    return {"exact": scores, "incomplete_turns": missing}


def transfer(items: list[Scenario]) -> list[Scenario]:
    """Reserve these surface forms. Targets and the split remain unchanged."""
    return [Scenario(item.kind, tuple((q.replace("What did the ", "What did our ")
            .replace("Recall the ", "Please recall the ").replace("Report the ", "Please report the ")
            .replace("Correction:", "Updated measurement:"), a) for q, a in item.turns), item.pair) for item in items]


def curriculum(training: list[Scenario]) -> list[Scenario]:
    """Practice copying a reading, then selecting one reading out of two."""
    result = []
    for item in training:
        if item.kind not in ("source_1", "source_2"):
            continue
        query, answer = item.turns[0]
        evidence, request = query.split(" Report ")
        one, two = evidence.split(" [2] ")
        source = one if item.kind == "source_1" else "[2] " + two
        target = request.split()[1]
        value = answer.split()[0]
        result.extend([
            Scenario("echo", ((f"Report {value} V.", f"{value} V."),), item.pair),
            Scenario("single", ((source + " Report " + request, answer),), item.pair),
            Scenario("short", ((f"{evidence} Report {target}.", answer),), item.pair),
            Scenario("recall", ((source[4:], "I noted the reading."),
                     (f"Recall the {target} reading.", f"The {target} reading is {value} V.")), item.pair),
        ])
    return result


def augment(items: list[Scenario]) -> list[Scenario]:
    """Vary prompt length and phrasing on the training side only."""
    rng = random.Random(SEED + 1)
    result = []
    for item in items:
        turns = []
        for question, answer in item.turns:
            prefix = rng.choice(("Now ", "Can you ", "Kindly ", "For me, ", ""))
            question = (question.replace("Report the ", prefix + "report the ")
                        .replace("Recall the ", prefix + "recall the ")
                        .replace("What did the ", "What did this ")
                        .replace("Correction:", rng.choice(("Revised:", "New reading:", "Correction:"))))
            turns.append((question, answer))
        result.append(Scenario(item.kind, tuple(turns), item.pair))
    return result


def question_first(items: list[Scenario]) -> list[Scenario]:
    """Keep evidence intact. A causal decoder can then see the question while encoding each source."""
    def reorder(text: str) -> str:
        if not text.startswith("["):
            return text
        sources, end, request = text.rpartition(" V. ")
        return request + " " + sources + end.rstrip() if end else text

    return [Scenario(item.kind, tuple((reorder(q), a) for q, a in item.turns), item.pair) for item in items]


def train(out: Path, steps: int = 4000, *, version: int = 4) -> dict:
    if not 1 <= steps <= 5000:
        raise ValueError("Expected 1 to 5000 steps.")
    if version not in (1, 2, 3, 4, 5):
        raise ValueError("Unknown dialogue experiment.")
    out.mkdir(parents=True, exist_ok=False)
    training, held = cases(reserve_readings=version == 5)
    paraphrases = transfer(held)
    baseline = version == 1
    warmup = [] if baseline else curriculum(training)
    if version >= 3:
        training += augment(training)
    # Deduplicate lexical pieces before fitting BPE. Exclude evaluation messages.
    texts = {text for item in training for qa in item.turns for text in qa}
    words = {word for text in texts for word in text.split()}
    vocab = sorted(words | {" " + word for word in words})
    codec = ByteBPETokenizer.train(vocab * 2, vocab_size=640)
    if version >= 4:
        training, held, warmup, paraphrases = map(question_first, (training, held, warmup, paraphrases))
    if version == 5:
        training = individual_training(training)
        warmup = [i for i in warmup if i.kind != "short"]
    inputs, targets = batch(codec, training)
    if warmup:
        easy_x, easy_y = batch(codec, warmup)
    if inputs.size(1) > 256:
        raise ValueError("Training sequence too long.")
    config = ModelConfig(vocab_size=codec.vocab_size, block_size=256, n_embed=64,
                         n_heads=4, n_kv_heads=2, n_layers=min(4, version + 1), dropout=0.)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = MedhaTransformer(config)
        before = evaluate(model, codec, held, individual=version == 5)
        optim = torch.optim.AdamW(model.parameters(), lr=.002)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.00025)
        weights = torch.ones(codec.vocab_size)
        for value in VALUES:
            for token in codec.encode(value):
                weights[token] = 8.
        if version >= 3:
            # Weight the abstention token just like an answerable number.
            weights[codec.encode(UNKNOWN)[0]] = 8.
        for step in range(steps):
            use_warmup = bool(warmup) and (step < steps // 6 or step % 8 == 0)
            x, y = (easy_x, easy_y) if use_warmup else (inputs, targets)
            rows = torch.randint(len(x), (16,))
            optim.zero_grad(set_to_none=True)
            if baseline:
                _, loss = model(x[rows], y[rows])
            else:
                logits, _ = model(x[rows])
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y[rows].flatten(), weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            scheduler.step()
            if step % 300 == 0:
                print("step", step, "loss", round(loss.item(), 5), flush=True)
    record = {"version": version, "auxiliary": len(warmup), "scope": "synthetic measurements",
              "individual_sources": version == 5, "seed": SEED, "steps": steps, "torch": str(torch.__version__),
              "training_rows": len(inputs), "held_out_scenarios": len(held),
              "parameters": sum(p.numel() for p in model.parameters()), "production_promotion_eligible": False,
              "training_sha256": hashlib.sha256(json.dumps([asdict(i) for i in training + warmup]).encode()).hexdigest(),
              "evaluation_sha256": hashlib.sha256(json.dumps([asdict(i) for i in held]).encode()).hexdigest()}
    path = out / "dialogue.pt"
    save_checkpoint(path, model, codec, training_state=record)
    net, loaded = load_checkpoint(path, "cpu")
    report = {**record, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "before": before, "after": evaluate(net, loaded, held, individual=version == 5),
              "transfer": evaluate(net, loaded, paraphrases, individual=version == 5)}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--version", type=int, choices=(1, 2, 3, 4, 5), default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(train(args.out, args.steps, version=args.version)))
