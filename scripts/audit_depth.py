"""Batched CPU audit of the 100-block continuation. Never execute generated programs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

from medha_local_llm import instruction_data as old, nivo_numbers, recall_data, remember, transfer_cases
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.train import Conversation
from scripts.audit_nivo_instructions import challenge


def original_lists() -> list[Conversation]:
    """Identical to the 40 programs in the prior draft's unseen.py."""
    rows = []
    for n in nivo_numbers.UNSEEN:
        for sign, word in (("<", "under"), (">", "over")):
            for op, expr in (("sum", "x"), ("count", "1")):
                text = f"Python function solve(xs) needed. Only use items strictly {word} {n}. Return their {op}."
                rows.append(dialogue(text, f"def solve(xs):\n    return sum({expr} for x in xs if x {sign} {n})\n"))
    return rows


def suites() -> dict[str, dict[str, list[Conversation]]]:
    return {
        "under_over": {"original": original_lists(),
                       "additional": recall_data.under_over(nivo_numbers.UNSEEN, test=True)},
        "lists": transfer_cases.programs(),
        "equations": transfer_cases.equations(),
        "unfamiliar": remember.conversations("new_names"),
        "fresh": recall_data.fresh_names(),
        "familiar": remember.conversations("test"),
        "tutoring": remember.tutoring("test"),
        "english": {"prior": transfer_cases.previous_dialogues()},
        "dialogue": old.test_sets()["new_dialogue"],
    }


@torch.inference_mode()
def play_batch(model, vocab, rows: list[Conversation]) -> list[tuple[bool, bool, bool]]:
    """Reuse identical greedy prefixes. On later turns feed only actual decoded replies."""
    history: list[Conversation] = [[] for _ in rows]
    complete, last, tree = [True] * len(rows), [False] * len(rows), [False] * len(rows)
    stopped = set()
    for turn in range(0, max(map(len, rows)), 2):
        batches = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(rows):
            if i in stopped or turn >= len(row):
                continue
            history[i].append(row[turn])
            prompt = tuple(vocab.encode_chat(history[i], add_assistant_prompt=True))
            batches[len(prompt)][prompt].append(i)
        for width, prompts in batches.items():
            keys = list(prompts)
            for j in range(0, len(keys), 32):
                group = keys[j:j+32]
                room = model.config.block_size - width
                replies = [[] for _ in group]
                if room > 0:
                    out = model.generate(torch.tensor(group), min(room, 64), top_k=1, top_p=1.,
                                         eos_token_id=vocab.eos_token_id)
                    replies = out[:, width:].tolist()
                for key, tokens in zip(group, replies, strict=True):
                    for i in prompts[key]:
                        if vocab.eos_token_id not in tokens:
                            stopped.add(i)
                            complete[i] = last[i] = False
                            continue
                        answer = tokens[:tokens.index(vocab.eos_token_id)]
                        expected = rows[i][turn + 1]["content"]
                        last[i] = answer == vocab.encode(expected)
                        complete[i] &= last[i]
                        decoded = vocab.decode(answer)
                        history[i].append({"role": "assistant", "content": decoded})
                        if expected.startswith("def solve(xs)"):
                            tree[i] = nivo_numbers.same_list_ast(decoded, expected)
    return list(zip(complete, last, tree, strict=True))


@torch.inference_mode()
def regression(model, vocab) -> dict:
    """Full-prefix exact matching like nivo_pilot.score, right padded for CPU throughput."""
    scores, work = {}, []
    for name, groups in {**old.test_sets(), **challenge()}.items():
        scores[name] = {}
        for lang, rows in groups.items():
            counter = scores[name][lang] = {"exact": 0, "total": len(rows),
                                          "sha256": hashlib.sha256(serialize(rows)).hexdigest()}
            for row in rows:
                prefix = vocab.encode_chat(row[:-1], add_assistant_prompt=True)
                reply = [*vocab.encode(row[-1]["content"]), vocab.eos_token_id]
                work.append((prefix + reply[:-1], reply, counter))
    work.sort(key=lambda item: len(item[0]))
    for i in range(0, len(work), 24):
        group = work[i:i+24]
        width = len(group[-1][0])
        x = torch.tensor([ids + [vocab.pad_token_id] * (width-len(ids)) for ids, _, _ in group])
        top = model(x)[0].argmax(-1).tolist()
        for predicted, (ids, target, counter) in zip(top, group, strict=True):
            counter["exact"] += int(predicted[len(ids)-len(target):len(ids)] == target)
    return scores


def audit(path: Path, full: bool = True) -> dict:
    model, vocab = load_checkpoint(path, "cpu")
    model.eval()
    groups = suites()
    flat = [row for group in groups.values() for row in old.flatten(group)]
    results = iter(play_batch(model, vocab, flat))
    summary = {}
    for label, categories in groups.items():
        counts = summary[label] = {}
        for lang, rows in categories.items():
            answers = [next(results) for _ in rows]
            counts[lang] = {"total": len(rows), "all": sum(a for a, _, _ in answers),
                            "last": sum(b for _, b, _ in answers),
                            "sha256": hashlib.sha256(serialize(rows)).hexdigest()}
            if label in ("under_over", "lists"):
                counts[lang]["matching_ast"] = sum(c for _, _, c in answers)
    report = {"sha256": digest(path), "depth": len(model.blocks), "pointer": model.word_pointer is not None,
              "parameters": sum(p.numel() for p in model.parameters()), "generated": summary}
    if full:
        report["regression"] = regression(model, vocab)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--generated-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.checkpoint, not args.generated_only), indent=2))
