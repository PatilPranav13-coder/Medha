"""Continue a v4 CPU checkpoint on synthetic graphs and short English conversations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import train
from medha_local_llm.deduction import Propagator
from medha_local_llm.deepen import activity
from medha_local_llm.inference_data import examples
from medha_local_llm.inference_pointer import RESPOND, VOCAB, InferencePointer, ShortReplies, cues
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.recovery_pointer import RecoveryPointer, pack


def graphs(count: int, size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """At each step supervise true and false evidence separately, including conflicts."""
    rng = torch.Generator().manual_seed(seed)
    pos = torch.rand(count, size, size, generator=rng) < 0.18
    no = torch.rand(count, size, size, generator=rng) < 0.06
    no = no | no.transpose(1, 2)
    back = pos.transpose(1, 2)
    edges = torch.stack([pos, back, no], dim=-1).float()
    # Each training graph is queried from one random node.
    yes = F.one_hot(torch.randint(size, (count,), generator=rng), size).bool()
    neg = torch.zeros_like(yes)
    sequence = [torch.stack([yes, neg], dim=-1)]
    for _ in range(size):
        neg = neg | (yes[:, :, None] & no).any(1) | (neg[:, :, None] & back).any(1)
        yes = yes | (yes[:, :, None] & pos).any(1)
        sequence.append(torch.stack([yes, neg], dim=-1))
    return edges, torch.stack(sequence, dim=1).float()


def fit_graph(net: Propagator, steps: int = 320) -> dict:
    edges, targets = graphs(2048, 5, 341)
    opt = torch.optim.AdamW(net.parameters(), lr=0.04)
    for _ in range(steps):
        i = torch.randint(len(edges), (64,))
        timestep = torch.randint(targets.size(1) - 1, (64,))
        prediction = net.step(edges[i], targets[i, timestep])
        loss = F.binary_cross_entropy(prediction, targets[i, timestep + 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        edges, expected = graphs(256, 8, 825)
        state = expected[:, 0]
        for _ in range(8):
            state = net.step(edges, state)
        exact = int(((state >= 0.5) == expected[:, -1].bool()).flatten(1).all(1).sum())
        confidence = float(torch.maximum(state, 1 - state).amin())
    return {
        "steps": steps,
        "train_graphs": 2048,
        "train_nodes": 5,
        "validation_nodes": 8,
        "validation_graphs": 256,
        "validation_exact": exact,
        "min_confidence": confidence,
    }


def fit_dialogue(module: ShortReplies, tok, steps: int = 480) -> dict:
    rows = examples()
    encoded = [cues(kind, text) for kind, text, _, _ in rows]
    x = pack(encoded)
    labels = torch.tensor([target for _, _, target, _ in rows])
    replies = [
        tok.encode(text, allow_special_tokens=False) + [tok.eos_token_id] if text else [] for _, _, _, text in rows
    ]
    ids = sorted({token for target in replies for token in target})
    if len(ids) > VOCAB or any(len(seq) > 40 for seq in replies):
        raise ValueError("Short-reply vocabulary or length exceeded.")
    module.token_ids[: len(ids)] = torch.tensor(ids)
    y = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([ids.index(i) for i in seq], dtype=torch.long) for seq in replies],
        batch_first=True,
        padding_value=-100,
    )
    opt = torch.optim.AdamW(module.parameters(), lr=0.013)
    for _ in range(steps):
        i = torch.randint(len(x), (64,))
        state, logits = module.encode(x[i])
        loss = F.cross_entropy(logits, labels[i])
        valid = labels[i].eq(RESPOND)
        if valid.any():
            target = y[i[valid]]
            prefix = F.pad(target[:, :-1], (1, 0), value=VOCAB)
            emb = module.embed(prefix.masked_fill(prefix < 0, VOCAB))
            hidden, _ = module.decoder(emb, state[valid].unsqueeze(0))
            loss = loss + F.cross_entropy(module.output(hidden).transpose(1, 2), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    module.eval()
    with torch.no_grad():
        matched = int(module.encode(x)[1].argmax(1).eq(labels).sum())
    return {
        "steps": steps,
        "examples": len(rows),
        "response_tokens": len(ids),
        "training_intents_correct": matched,
        "sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
    }


def tune(source: Path, out: Path) -> dict:
    def fit_modules(head: InferencePointer, tok) -> dict:
        return {"logic": fit_graph(head.logic), "dialogue": fit_dialogue(head.dialogue, tok)}

    return continue_checkpoint(source, out, RecoveryPointer, InferencePointer, fit_modules)


def continue_checkpoint(
    source: Path, out: Path, parent_type: type[RecoveryPointer], extension: type[RecoveryPointer], fit_modules: Callable
) -> dict:
    """Fit only the extension and verify all parent tensors after training."""
    if out.exists() or source.resolve() == out.resolve():
        raise FileExistsError(out)
    before = digest(source)
    net, tok = load_checkpoint(source, "cpu")
    if len(net.blocks) != 100 or type(net.word_pointer) is not parent_type:
        raise ValueError(f"A 100-layer {parent_type.__name__} checkpoint is required.")
    net.requires_grad_(False)
    original = {key: value.clone() for key, value in net.state_dict().items()}
    torch.manual_seed(42)
    head = extension(tok)
    # Only new modules enter the optimizers. Copy buffers as well as parameters.
    prior = net.word_pointer.state_dict()
    with torch.no_grad():
        for key, value in prior.items():
            head.state_dict()[key].copy_(value)
    for name, parameter in head.named_parameters():
        parameter.requires_grad_(name not in prior)
    net.word_pointer = head
    result = {
        "parent_sha256": before,
        "seed": 42,
        **fit_modules(head, tok),
    }
    net.eval()
    result["parameters"] = sum(p.numel() for p in net.parameters())
    result["trained_parameters"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    result["block_rms"] = activity(net, torch.tensor([tok.encode("A short test of decoder depth.")]))
    if not all(v > 0 for v in result["block_rms"]) or not all(torch.isfinite(p).all() for p in net.parameters()):
        raise RuntimeError("Non-finite weights or inactive block.")
    state = net.state_dict()
    if digest(source) != before or any(not torch.equal(state[k], v) for k, v in original.items()):
        raise RuntimeError("Source or frozen weights changed.")
    train._publish(out, net, tok, False, result)
    restored, other = load_checkpoint(out, "cpu")
    check = restored.state_dict()
    if other.state() != tok.state() or any(not torch.equal(check[k], v) for k, v in state.items()):
        raise RuntimeError("Checkpoint verification failed.")
    return {"training": result, "sha256": digest(out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(args.source, args.out), indent=2))
