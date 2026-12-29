"""Test transfer to changed entities, directions and outputs and measure repeat rates."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest
from scripts.audit_depth import play_batch
from scripts.audit_informal import SCENARIOS


def tasks():
    sets = {k: [] for k in ("classes", "races", "requirements", "events", "capabilities", "groups", "weekdays")}
    for x, y, z in (("geckos", "lizards", "reptiles"), ("sloops", "boats", "vehicles"), ("daxs", "fens", "meeps")):
        prefix = f"All {y} are {z}. {x.capitalize()} are {y}. "
        sets["classes"] += [
            (prefix + f"Does it follow that {a} are {b}?", label)
            for a, b, label in ((x, z, "Yes"), (z, x, "Unknown"), (y, x, "Unknown"))
        ]
    for a, b, c in (("Zara", "Ruth", "Ken"), ("Omar", "Yuki", "Anu"), ("Finn", "Otto", "Len")):
        prefix = f"{b} ran slower than {a}. {c} ran slower than {b}. "
        sets["races"] += [
            (prefix + f"Did {x} outrun {y}?", label)
            for x, y, label in ((a, c, "Yes"), (c, a, "No"), (a, "Adrian", "Unknown"))
        ]
    for name, verb, past, thing in (
        ("Jill", "board", "boarded", "ticket"),
        ("Lily", "join", "joined", "badge"),
        ("Jay", "travel", "traveled", "visa"),
    ):
        prefix = f"You can only {verb} with a {thing}. "
        sets["requirements"] += [
            (prefix + f"{name} {past}. Did {name} have a {thing}?", "Yes"),
            (prefix + f"{name} had a {thing}. Did {name} {verb}?", "Unknown"),
            (prefix + f"{name} did not have a {thing}. Did {name} {verb}?", "No"),
        ]
    for verb, past, subject, adj in (
        ("snows", "snowed", "roof", "white"),
        ("drizzles", "drizzled", "bench", "damp"),
        ("hails", "hailed", "car", "dented"),
    ):
        prefix = f"If it {verb}, the {subject} gets {adj}. "
        sets["events"] += [
            (prefix + f"It {past}. Did the {subject} get {adj}?", "Yes"),
            (prefix + f"The {subject} is {adj}. Did it {verb[:-1]}?", "Unknown"),
            (prefix + f"The {subject} is not {adj}. Did it {verb[:-1]}?", "No"),
        ]
    for a, b, action in (("sailor", "diver", "dance"), ("captain", "chef", "skate"), ("painter", "singer", "swim")):
        for quantifier, label in (("All", "Yes"), ("No", "No")):
            sets["capabilities"].append(
                (f"{quantifier} {b}s can {action}. Kai is a {a} and a {b}. Can Kai {action}?", label)
            )
        sets["capabilities"].append((f"No {b}s can {action}. Pia is a {a}. Can Pia {action}?", "Unknown"))
    for x, y, a, b, n in (
        ("Six", "four", "bags", "apples", 24),
        ("Seven", "eight", "crates", "pears", 56),
        ("Twelve", "three", "plates", "dates", 36),
    ):
        sets["groups"] += [
            (f"{x} {a} contain {y} {b} each. How many {b} are there?", str(n)),
            (f"{x} {a} hold {y} {b} each. How many {b} in total?", str(n)),
            (f"There are 13 {a} with 5 {b} each. How many {b} are there?", "65"),
        ]
    for start, after, before in (
        ("Monday", "Thursday", "Saturday"),
        ("Sunday", "Wednesday", "Friday"),
        ("Tuesday", "Friday", "Sunday"),
    ):
        sets["weekdays"] += [
            (f"Today is {start}. What day will it be in three days?", after),
            (f"Today is {start}. What day was it two days ago?", before),
            (f"Today is {start}. What day will it be in 14 days?", start),
        ]
    return {key: [dialogue(q, a) for q, a in rows] for key, rows in sets.items()}


REPEATS = {
    "gratitude": ("hey thanks a lot", "thanks, that was helpful", "thanks again for helping"),
    "confusion": ("I'm kinda confused", "I still don't understand it", "sorry but I'm still lost"),
    "closing": ("ok, I gotta go", "well, see you later", "bye then"),
    "support": ("today was just awful", "I've had such a rough day", "I'm still feeling down"),
    "success": ("hey, I solved it", "I finally got it working", "I did it again"),
}


@torch.inference_mode()
def conversation(model, tok, turns):
    history = []
    replies = []
    for intent, text in turns:
        history.append({"role": "user", "content": text})
        ids = tok.encode_chat(history, add_assistant_prompt=True)
        room = model.config.block_size - len(ids)
        if room <= 0:
            break
        tokens = model.generate(torch.tensor([ids]), min(40, room), top_k=1, eos_token_id=tok.eos_token_id)[
            0, len(ids) :
        ].tolist()
        if tok.eos_token_id not in tokens:
            break
        response = tok.decode(tokens[: tokens.index(tok.eos_token_id)])
        history.append({"role": "assistant", "content": response})
        replies.append((intent, " ".join(re.findall(r"[a-z]+", response.lower()))))
    return replies


def dialogue_scores(model, tok, chats):
    matched = repeated = complete = valid = 0
    distinct = set()
    for turns in chats:
        seen = set()
        replies = conversation(model, tok, turns)
        good = len(replies) == len(turns)
        for intent, text in replies:
            hit = any(re.search(r"\b" + re.escape(cue) + r"\b", text) for cue in SCENARIOS[intent][1])
            matched += int(hit)
            repeated += int(text in seen)
            good &= hit and text not in seen
            if hit:
                distinct.add(text)
            seen.add(text)
        complete += int(good)
        valid += len(replies)
    return dict(
        chats=len(chats),
        total=sum(map(len, chats)),
        finished_turns=valid,
        matched=matched,
        different_matched=len(distinct),
        repeats=repeated,
        complete=complete,
    )


def audit(path):
    model, tok = load_checkpoint(path, "cpu")
    result = {"sha256": digest(path), "groups": {}}
    for key, rows in tasks().items():
        result["groups"][key] = {
            "total": len(rows),
            "exact": sum(a for a, _, _ in play_batch(model, tok, rows)),
            "sha256": hashlib.sha256(serialize(rows)).hexdigest(),
        }
    result["single"] = dialogue_scores(model, tok, [[(k, x)] for k, (prompts, _) in SCENARIOS.items() for x in prompts])
    result["repeated"] = dialogue_scores(model, tok, [[(k, x) for x in prompts] for k, prompts in REPEATS.items()])
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([audit(Path(arg)) for arg in sys.argv[1:]], indent=2))
