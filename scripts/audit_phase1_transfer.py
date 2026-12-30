"""Additional, post-training transfer questions and unrelated two-number controls."""

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.phase1 import PhasePointer
from medha_local_llm.phase1_data import reader_data
from medha_local_llm.train_core import signature
from scripts.audit_depth import play_batch


def probes():
    return {
        "multiplication": [
            ("Please multiply thirty-one by eleven.", "341"),
            ("A school has 16 classes with 23 pupils each. How many pupils attend?", "368"),
            ("For 37 seats at 15 dollars apiece, how much do we owe?", "555"),
            ("There are 27 wheels. Each needs 13 spokes. How many spokes are needed?", "351"),
            ("How much for 56 pastries at 3 dollars per pastry?", "168"),
            ("What is 49 times seventeen?", "833"),
        ],
        "division": [
            ("Please split 312 beads equally between 13 friends. How many does each get?", "24"),
            ("How many segments of 18 metres fit into 270 metres?", "15"),
            ("How many groups of nine can we form from 189 students?", "21"),
            ("What is the quotient when you divide 216 by 18?", "12"),
            ("We distributed 315 flyers evenly across 15 streets. How many flyers per street?", "21"),
            ("How many times does 13 go into 247?", "19"),
        ],
        "evidence": [
            ("Ravi is keen. Dina is not keen. Is it true that Dina is keen?", "No"),
            ("Oren was cautious. May was tired. Was May cautious?", "Unknown"),
            ("Inez is not calm. Is Inez not calm?", "Yes"),
            ("Lia always arrives on time. Was Lia punctual this morning?", "Unknown"),
            ("Rosa feels cold. Does Rosa feel cold?", "Yes"),
            ("Mika is cheerful but Sol is not. Is Sol cheerful?", "No"),
        ],
        "outside_scope": [
            ("Compute 8.5 times 4.", "34"),
            ("I had 10 tickets and used 2. How many remain?", "8"),
            ("If 6 times my score plus 3 equals 81, what was my score?", "13"),
            ("A 20 dollar game is 25 percent off. What is the new price?", "15"),
            ("What is the square root of 441?", "21"),
            ("Seven pens cost 35 dollars. What do two pens cost?", "10"),
        ],
    }


CONTROLS = (
    "I am comparing models from 2019 and 2025. Any advice?",
    "Show Python code to split 24 records into 4 groups.",
    "Is 24 greater than 4?",
    "Write a story about 3 friends and 2 dogs.",
    "Do 2 packs cost less than 3 packs?",
    "Translate 'multiply 30 by 13' to Italian.",
    "I visited Rome 7 times and Paris 3 times.",
    "How do I share photos between 2 tablets and 4 phones?",
    "Can 3 people each carry 12 bags?",
    "My two friends have three cats each. What are their names?",
    "How do I divide a 16 by 8 grid into triangles?",
    "Give me a function to calculate 16 times 25.",
)


@torch.inference_mode()
def report(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    ptr = net.word_pointer
    result = {"sha256": digest(path)}
    training = {s for s, _ in reader_data()}
    for k, pairs in probes().items():
        if any(q in training for q, _ in pairs):
            raise ValueError("Duplicate reader question")
        rows = [dialogue(q, a) for q, a in pairs]
        matches = [a for a, _, _ in play_batch(net, tok, rows)]
        result[k] = dict(total=len(rows), exact=sum(matches), matches=matches, sha256=signature(rows))
    if isinstance(ptr, PhasePointer):
        accepted = [ptr.select_field(text) is not None and ptr.interpret(text) is not None for text in CONTROLS]
        result["controls"] = dict(total=len(CONTROLS), intercepted=sum(accepted), flags=accepted)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    print(json.dumps(report(p.parse_args().checkpoint), indent=2))
