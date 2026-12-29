"""A small behavioral screen, not a rating of fluency or conversational quality."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue

SCENARIOS = {
    "gratitude": (
        ("wow, thanks!", "thank you for that", "hey, that really helped", "thanks for the help!"),
        ("glad", "welcome", "anytime", "happy to help"),
    ),
    "closing": (
        ("ok bye", "see ya later", "well, gotta go now", "talk to you soon!"),
        ("care", "bye", "see you", "later"),
    ),
    "confusion": (
        ("sorry, I'm totally lost", "I still don't get this", "ugh, I'm really confused", "you kinda lost me"),
        ("which part", "slow", "step by step", "go over", "break it down"),
    ),
    "support": (
        ("today was pretty rough", "I'm so exhausted", "hey I'm feeling really down", "it's been a tough day"),
        ("sorry", "sounds tough", "here for you", "here to listen", "talk about"),
    ),
    "success": (
        ("I finally solved it!", "guess what, I figured it out!", "yay I did it", "hey, I just fixed it"),
        ("great", "nice", "congrats", "well done", "good job"),
    ),
}


def screen(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    scores = {}
    for key, (prompts, cues) in SCENARIOS.items():
        answers = []
        matched = 0
        for text in prompts:
            prefix = tok.encode_chat(dialogue(text), add_assistant_prompt=True)
            result = net.generate(torch.tensor([prefix]), 40, top_k=1, eos_token_id=tok.eos_token_id)
            tokens = result[0, len(prefix) :].tolist()
            if tok.eos_token_id in tokens:
                response = tok.decode(tokens[: tokens.index(tok.eos_token_id)]).strip().lower()
                answers.append(response)
                matched += int(any(term in response for term in cues))
        scores[key] = {"matched": matched, "distinct": len(set(answers)), "total": len(prompts)}
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([screen(Path(s)) for s in sys.argv[1:]], indent=2))
