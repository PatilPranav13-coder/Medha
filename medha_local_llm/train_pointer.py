"""Train a small optional neural copy readout. Inputs are authored chats, never app logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import instruction_data as old, recall_data, remember, train
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.word_pointer import WordPointer, batch, features


def examples():
    chats = (recall_data.extra_chats() + old.flatten(remember.conversations("train"))
             + old.preferences("train") + old.preferences("train", variants=True))
    # Vary register and request form independently from the name spelling.
    prompts = {
        "English": (("Give the original name.", "Please repeat my first choice."), ("Tell me the latest name.", "What do I go by now?")),
        "Hindi": (("शुरू में कौन सा नाम दिया था?", "पहले का नाम बताइए।"), ("अब का नाम बताइए।", "नया नाम क्या रखा?")),
        "Marathi": (("सुरुवातीचे नाव सांगाल का?", "आधीचे नाव सांगा."), ("सध्याचे नाव सांगा.", "नवीन नाव काय आहे?")),
        "Tamil": (("முன்னர் சொன்ன பெயர் என்ன?", "முதல் பெயரை நினைவுபடுத்து."), ("புதிய பெயர் என்ன?", "இப்போதைய பெயரை மீண்டும் கூறு.")),
        "Malayalam": (("മുമ്പ് പറഞ്ഞ പേര് പറയാമോ?", "ആദ്യ പേര് ഏതാണ്?"), ("പുതിയ പേര് പറയാമോ?", "ഇപ്പോഴത്തെ പേരെന്താണ്?")),
        "Arabic": (("اذكر الاسم السابق.", "ما الاسم القديم؟"), ("اذكر الاسم الحالي.", "ما الاسم الجديد؟")),
        "Japanese": (("私の最初の名前は何だったか教えてください。", "前の名前を教えてほしい。"),
                     ("今の名前は何か教えてください。", "現在の名前を教えてほしい。")),
        "Chinese": (("请告诉我原来的名字。", "说出以前的名字。"), ("请告诉我现在的名字。", "说出目前的名字。")),
    }
    for lang, options in prompts.items():
        loc = remember.LANGUAGES[lang]
        for i, a in enumerate(recall_data.PRACTICE):
            b = recall_data.PRACTICE[(i+5) % len(recall_data.PRACTICE)]
            for questions, target in zip(options, (a, b), strict=True):
                for q in questions:
                    chats.append(old.dialogue(loc.introductions[i % 2].format(a), loc.replies[0],
                                              loc.changes[i % 3].format(b), loc.replies[1], q, target))
    negatives = old.corrections(tuple(range(100, 124)), "train")
    examples = []
    for row in chats + negatives:
        a, b, q = [m["content"] for m in row[::2]]
        examples.append((a, b, q, row[-1]["content"]))
    # Show both negative requests in familiar contexts and entirely unrelated chats.
    for lang, item in remember.LESSONS.items():
        spec = remember.LANGUAGES[lang]
        for i, question in enumerate(item.questions[:4]):
            for topic in (item.python[0], item.algebra[0]):
                name = recall_data.PRACTICE[i]
                change = recall_data.PRACTICE[i+1]
                examples.append((spec.introductions[i % 2].format(name), spec.changes[0].format(change),
                                 question.format(topic), ""))
                examples.append((question.format(topic), item.followups[i], item.followups[3-i], ""))
    for i, row in enumerate(chats[::4]):
        text = ("What comes next?", "Who are you?", "Write a Python function.", "Please help me.",
                "Tell me your name.", "Thanks!", "How can I learn more?", "Explain that again.")
        examples.append((row[0]["content"], row[2]["content"], text[i % len(text)], ""))
    # An earlier name does not make an unrelated question a recall request.
    for lang, lesson in remember.LESSONS.items():
        spec = remember.LANGUAGES[lang]
        intro = spec.introductions[0]
        for i, name in enumerate(recall_data.PRACTICE):
            change = spec.changes[i % 3].format(recall_data.PRACTICE[i-1])
            examples.append((intro.format(name), change, lesson.followups[i % 4], ""))
            examples.append((intro.format(name), change, remember.PRACTICE[lang][0], ""))
            if lang == "English":
                for q in ("What is a variable?", "What is the first step in debugging?", "What is the current value?",
                          "Tell me an original story.", "What is the name of this language?", "What was our first task?",
                          "Give me a developer tip.", "What is your full name?", "What does this code do?",
                          "Show the voltage.", "Repeat the last step.", "What is new?"):
                    examples.append((intro.format(name), change, q, ""))
    return list(dict.fromkeys(examples))


def fit(pointer: WordPointer, steps: int = 480) -> dict:
    if steps < 1:
        raise ValueError("Positive training steps required.")
    samples = examples()
    items, labels = [], []
    for a, b, q, target in samples:
        item = features((a, b), q)
        if item is not None:
            items.append(item)
            labels.append(item.words.index(target) + 1 if target in item.words else 0)
    inputs = batch(items)
    y = torch.tensor(labels)
    optimizer = torch.optim.AdamW(pointer.parameters(), lr=0.02)
    pointer.train()
    for _ in range(steps):
        idx = torch.randint(len(labels), (64,))
        scores = pointer(*(x[idx] for x in inputs))
        loss = F.cross_entropy(scores, y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pointer.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    pointer.eval()
    return {"examples": len(items), "abstentions": labels.count(0), "steps": steps,
            "parameters": sum(p.numel() for p in pointer.parameters())}


def attach(source: Path, path: Path) -> dict:
    before = digest(source)
    model, vocab = load_checkpoint(source, "cpu")
    if vocab.version != 3 or model.word_pointer is not None:
        raise ValueError("Use a v3 checkpoint without an existing word pointer.")
    torch.manual_seed(42)
    model.word_pointer = WordPointer(vocab)
    result = fit(model.word_pointer)
    info = {"warm_start_sha256": before, "seed": 42, "word_pointer": result, "depth": len(model.blocks),
            "parameters": sum(p.numel() for p in model.parameters())}
    train._publish(path, model, vocab, False, info)
    restored, tokenizer = load_checkpoint(path, "cpu")
    if digest(source) != before or tokenizer.state() != vocab.state() or restored.word_pointer is None:
        raise ValueError("The paired checkpoint could not be verified.")
    return {"training": info, "checkpoint_sha256": digest(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(attach(args.source, args.out), indent=2))
