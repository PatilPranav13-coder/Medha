"""Held-out wording tests. Measure canonical completions, not arbitrary solution quality."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import torch
from pypdf import PdfReader

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.studio import respond
from medha_local_llm.studio_data import DIALOGUES, PROGRAMS
from medha_local_llm.studio_model import load_studio, words
from medha_local_llm.train_studio import curriculum

CODE = [
    "discard duplicates while preserving order",
    "reverse the letters in a string",
    "tell whether my text is a palindrome",
    "get the GCD for a pair of integers",
    "count how many vowels a phrase has",
    "return the factorial of n",
    "compute the average of the entries",
    "flatten a nested array one layer deep",
    "get the Fibonacci number at index n",
    "return the sum of the squares in a list",
    "tell me whether n is prime",
    "locate a key with binary search",
]
CHAT = [
    "My interview is coming up and I'm nervous.",
    "I'm overwhelmed by everything at work.",
    "I just got the job!",
    "I have been feeling lonely lately.",
    "I failed an important exam yesterday.",
    "I find it really hard to focus.",
    "Could you help me learn Python from scratch?",
    "I need a study schedule for my exams.",
    "My code is crashing. Could you help me debug it?",
    "Teach me a lesson about binary search.",
    "I'd like a lesson on gradient descent.",
    "Teach me about photosynthesis in plants.",
    "Give me a tutorial about transformer neural networks.",
    "Teach me about Ohm's law.",
    "I want to learn about the water cycle.",
]
ART = [
    ("Sketch a view of mountain peaks at sunset", "mountains"),
    ("Paint an alpine landscape at night", "mountains"),
    ("Create a picture of a desert at dawn", "desert"),
    ("Draw rolling sand dunes in daylight", "desert"),
    ("Generate a moonlit ocean wallpaper", "ocean"),
    ("Illustrate seaside cliffs at sunrise", "ocean"),
]
CONTROLS = (
    "Do not draw a mountain.",
    "What is a PDF?",
    "What is the password for my laptop?",
    "Please summarize the history of architecture.",
    "Can you explain how an image is stored?",
    "Write a Python program to save a CSV.",
    "Give me a recipe for banana bread.",
    "I am going shopping.",
    "Show me a story about two friends.",
    "How do I read a Word document in Python?",
    "Solve 9x + 5 = 23",
    "Calculate 23 times 45.",
)


def examples():
    result = []
    for i, task in enumerate(CODE):
        for language, j in (("Python", 1), ("JavaScript", 2)):
            q = f"Please build a {language} function named demo{i} to {task}."
            target = re.sub(r"^((?:def|function) )\w+", lambda m: m[1] + f"demo{i}", PROGRAMS[i][j])
            result.append((language, q, target))
    for q, (_, answer, _) in zip(CHAT, DIALOGUES, strict=True):
        result.append(("chat", q, answer))
    _, _, rows, validation = curriculum()
    seen = {tuple(words(t)) for _, t, _ in rows + validation}
    if any(tuple(words(q)) in seen for _, q, _ in result) or any(tuple(words(q)) in seen for q, _ in ART):
        raise ValueError("Prompt overlap.")
    return result


@torch.inference_mode()
def audit(parent: Path, skill: Path) -> dict:
    base, tok = load_checkpoint(parent, "cpu")
    net = load_studio(skill, parent, base)
    cases = examples()
    scores = {}
    for label, q, target in cases:
        ids = tok.encode_chat([{"role": "user", "content": q}], add_assistant_prompt=True)
        response = base.generate(
            torch.tensor([ids]),
            min(128, base.config.block_size - len(ids)),
            top_k=1,
            top_p=1.0,
            eos_token_id=tok.eos_token_id,
        )
        old = tok.decode(response[0, len(ids) :].tolist(), skip_special_tokens=True).strip()
        answer = respond(net, q)
        reply = answer["reply"] if answer else old
        row = scores.setdefault(label, dict(total=0, before=0, after=0, files=0, missed=[]))
        row["total"] += 1
        row["before"] += int(old == target)
        row["after"] += int(reply == target)
        if target != reply:
            row["missed"].append(row["total"] - 1)
        if answer and "file" in answer:
            row["files"] += int(base64.b64decode(answer["file"]["data"], validate=True).decode().strip() == target)
    follow = 0
    for q, (_, first, second) in zip(CHAT, DIALOGUES, strict=True):
        a = respond(net, q)
        if a and a["reply"] == first:
            b = respond(net, "Tell me more.", q, a["reply"])
            follow += int(bool(b and b["reply"] == second))
    images = []
    for q, subject in ART:
        answer = respond(net, q)
        if answer and "file" in answer:
            data = base64.b64decode(answer["file"]["data"], validate=True)
            assert data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) == (800, 500)
            images.append(
                dict(subject=subject, matched=subject in answer["reply"], sha256=hashlib.sha256(data).hexdigest())
            )
    docs = []
    for kind, value in (
        ("PDF", "Violet Lake (north)"),
        ("Word document", "पुणे & 東京 <3"),
        ("Markdown", "**Notes**"),
        ("plain text", "Measurements in mm"),
    ):
        answer = respond(net, f"Please prepare a {kind}: {value}")
        data = base64.b64decode(answer["file"]["data"], validate=True)
        if kind == "PDF":
            text = PdfReader(io.BytesIO(data), strict=True).pages[0].extract_text()
        elif kind == "Word document":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                text = "".join(ElementTree.fromstring(z.read("word/document.xml")).itertext())
        else:
            text = data.decode()
        docs.append(value in text)
    lessons = 0
    for i, topic in enumerate(
        ("binary search", "gradient descent", "photosynthesis", "transformers in AI", "Ohm's law", "the water cycle"), 9
    ):
        result = respond(net, f"Make a PDF study guide about {topic}.")
        if result and "file" in result:
            data = base64.b64decode(result["file"]["data"], validate=True)
            txt = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(data), strict=True).pages)
            actual = "".join(txt.split())
            expected = "".join("".join(DIALOGUES[i][1:]).split())
            lessons += int(actual == "Nivo" + expected + "Page1")
    return dict(
        parent=digest(parent),
        checkpoint=digest(skill),
        scores=scores,
        followups=dict(correct=follow, total=len(CHAT)),
        pictures=dict(total=len(ART), results=images),
        documents=docs,
        pdf_guides=dict(total=6, exact=lessons),
        controls=dict(total=len(CONTROLS), intercepted=[i for i, q in enumerate(CONTROLS) if respond(net, q)]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("studio", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.parent, args.studio), indent=2))
