"""Fit the English extension on authored practice only, keeping the parent intact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm.conversation_data import DATA, practice
from medha_local_llm.conversation_pointer import (
    FAMILIES,
    LIMIT,
    TOKENS,
    VARIANTS,
    ConversationPointer,
    Dialogue,
    signals,
)
from medha_local_llm.english import FORMS
from medha_local_llm.inference_pointer import InferencePointer
from medha_local_llm.recovery_pointer import features, pack
from medha_local_llm.train_inference import continue_checkpoint
from medha_local_llm.train_recovery import fit


def fit_speed(head: ConversationPointer) -> dict:
    predicates = [("competed with", "met", "was as fast as", "did not outrun", "matched", "finished with"), *FORMS]
    return fit(
        head.speed,
        [(features("race", phrase), label) for label, group in enumerate(predicates) for phrase in group],
        300,
    )


def fit_social(module: Dialogue, tok, steps: int = 400) -> dict:
    rows = practice()
    x = pack([signals(text) for text, _, _ in rows])
    y = torch.tensor([group for _, group, _ in rows])
    z = torch.tensor([style for _, _, style in rows])
    if len(DATA) != FAMILIES or any(len(group) != VARIANTS for group in DATA):
        raise ValueError("Practice families do not match the model.")
    replies = [tok.encode(text, allow_special_tokens=False) + [tok.eos_token_id] for group in DATA for text, _ in group]
    ids = sorted({i for reply in replies for i in reply})
    if len(ids) > TOKENS or max(map(len, replies)) > LIMIT:
        raise ValueError("Response vocabulary or length exceeded.")
    module.token_ids[: len(ids)] = torch.tensor(ids)
    codes = torch.arange(len(replies))
    target = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([ids.index(i) for i in reply]) for reply in replies], batch_first=True, padding_value=-100
    )
    previous = F.pad(target[:, :-1], (1, 0), value=TOKENS)
    previous = previous.masked_fill(previous < 0, TOKENS)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.014)
    module.train()
    for _ in range(steps):
        i = torch.randint(len(x), (96,))
        logits, styles = module.score(x[i])
        positives = y[i] > 0
        loss = F.cross_entropy(logits, y[i])
        if positives.any():
            loss = loss + F.cross_entropy(styles[positives, y[i][positives] - 1], z[i][positives])
        h, _ = module.decoder(module.embed(previous), module.codes(codes).unsqueeze(0))
        loss = loss + F.cross_entropy(module.output(h).transpose(1, 2), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    module.eval()
    with torch.no_grad():
        hits = int((module.score(x)[0].argmax(-1) == y).sum())
        for code, expected in enumerate(replies):
            output = module.generate(code, tok.eos_token_id)
            if not output or output[0] != expected[:-1] or output[1] < 0.95:
                raise RuntimeError(f"Unreliable decoder code {code}")
    return {
        "examples": len(rows),
        "steps": steps,
        "response_tokens": len(ids),
        "training_intents_correct": hits,
        "sequences": len(replies),
        "sha256": hashlib.sha256(json.dumps([rows, DATA]).encode()).hexdigest(),
    }


def fit_modules(head: ConversationPointer, tok) -> dict:
    return {"direction": fit_speed(head), "conversation": fit_social(head.social, tok)}


def tune(source: Path, out: Path) -> dict:
    return continue_checkpoint(source, out, InferencePointer, ConversationPointer, fit_modules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(args.source, args.out), indent=2))
