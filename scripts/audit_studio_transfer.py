"""Post-selection prompts. Treat these as development data after the first evaluation."""

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.studio import respond
from medha_local_llm.studio_data import DIALOGUES, PROGRAMS
from medha_local_llm.studio_model import load_studio, words
from medha_local_llm.train_studio import curriculum

CODING = [
    "Can you code a way to keep the first occurrence of each duplicate in Python?",
    "In JS, flip the characters of a word in reverse order.",
    "I want Python to tell me if a word is a palindrome.",
    "Give me JavaScript for Euclid's GCD algorithm.",
    "Show a Python implementation of vowel counting.",
    "In JavaScript can you calculate a number's factorial?",
    "What's the arithmetic average of a list? Write Python.",
    "Use JS to turn an array of arrays into a flat array.",
    "Please show the Fibonacci algorithm in Python.",
    "I need JS code for summing squares.",
    "How do I check primality in Python?",
    "Can you provide a binary search implementation in JavaScript?",
]
CONVERSATION = [
    "I have an interview on Friday and I'm worried I'll freeze.",
    "My workload feels impossible right now.",
    "I got promoted this week!",
    "I'm feeling lonely since moving away.",
    "I didn't pass my test. I feel bad about it.",
    "I keep getting distracted when I try to study.",
    "I'd love to learn Python. How do I begin?",
    "Could you help me plan my exam revision?",
    "Can you help me debug a program that keeps crashing?",
    "Teach me the idea behind binary search.",
    "Could I have a short lesson on gradient descent?",
    "Teach me why plants need sunlight for photosynthesis.",
    "Give me a beginner's guide to Transformers in machine learning.",
    "I need an overview of the relationship between voltage and current.",
    "Please teach me the water cycle in simple language.",
]
SCENES = [
    ("Paint the mountain range in morning light.", "mountains"),
    ("Make a landscape of alpine peaks under a starry sky.", "mountains"),
    ("Please illustrate the desert in daylight.", "desert"),
    ("Draw a picture of dunes under the moon.", "desert"),
    ("Can you sketch the ocean at noon?", "ocean"),
    ("Create an illustration of the coast at sunset.", "ocean"),
]
OTHER = [
    "Write a Python database migration.",
    "Can you draw a kitten in a basket?",
    "Generate an image of a bicycle.",
    "What can I do in Mumbai this weekend?",
    "How do I cook rice?",
    "Explain the circulatory system.",
    "Should I buy an umbrella?",
    "Tell me something surprising about comets.",
]


@torch.inference_mode()
def check(parent: Path, sidecar: Path) -> dict:
    base, tok = load_checkpoint(parent, "cpu")
    net = load_studio(sidecar, parent, base)
    _, _, train, val = curriculum()
    previous = {tuple(words(s)) for _, s, _ in train + val}
    model_inputs = {tuple(net.reader.ids(m, s)) for m, s, _ in train + val}
    result = {"checkpoint": digest(sidecar)}
    for key, questions, mode in (("code", CODING, "code"), ("chat", CONVERSATION, "chat")):
        new = old = follow = novel = novel_correct = 0
        for i, q in enumerate(questions):
            if tuple(words(q)) in previous:
                raise ValueError("Duplicate prompt")
            different = tuple(net.reader.ids(mode, q)) not in model_inputs
            novel += int(different)
            target = PROGRAMS[i][1 + i % 2] if mode == "code" else DIALOGUES[i][1]
            ids = tok.encode_chat([{"role": "user", "content": q}], add_assistant_prompt=True)
            out = base.generate(
                torch.tensor([ids]),
                min(128, base.config.block_size - len(ids)),
                top_k=1,
                top_p=1.0,
                eos_token_id=tok.eos_token_id,
            )
            prior = tok.decode(out[0, len(ids) :].tolist(), skip_special_tokens=True).strip()
            old += int(prior == target)
            route = respond(net, q)
            reply = route["reply"] if route else prior
            new += int(reply == target)
            novel_correct += int(different and reply == target)
            if mode == "chat" and target == reply:
                reply2 = respond(net, "What next?", q, reply)
                follow += int(bool(reply2 and reply2["reply"] == DIALOGUES[i][2]))
        result[key] = dict(
            before=old, after=new, total=len(questions), distinct_reader_inputs=novel, distinct_correct=novel_correct
        )
        if key == "chat":
            result[key]["both_turns"] = follow
    art = 0
    for prompt, subject in SCENES:
        response = respond(net, prompt)
        art += int(bool(response and "file" in response and subject in response["reply"]))
    result["png"] = dict(correct_scene=art, total=len(SCENES))
    result["other"] = dict(
        total=len(OTHER),
        intercepted=sum(bool(respond(net, q)) for q in OTHER),
        created_files=sum("file" in (respond(net, q) or {}) for q in OTHER),
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("studio", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.parent, args.studio), indent=2))
