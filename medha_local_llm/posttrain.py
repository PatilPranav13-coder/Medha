"""Completion-only updates for native Medha checkpoints. No model downloads or tool execution."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from medha_local_llm.copy_supervision import aligned_loss, lexical_ids
from medha_local_llm.model import MedhaTransformer
from medha_local_llm.preferences import Pair, load_splits
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import _publish, chat_batch, load_verified_checkpoint


@dataclass(frozen=True)
class Responses:
    inputs: Tensor
    targets: Tensor
    mask: Tensor

    @classmethod
    def pack(cls, samples: list[tuple[list[int], list[int]]], pad: int, limit: int, device: torch.device) -> Responses:
        """A sampled padding ID is an action. Only padding added by this method is ignored."""
        width = max(len(prompt) + len(reply) for prompt, reply in samples)
        if width - 1 > limit:
            raise ValueError("Preference exceeds model window.")
        tokens = torch.full((len(samples), width), pad, dtype=torch.long)
        mask = torch.zeros((len(samples), width - 1), dtype=torch.bool)
        for i, (prompt, reply) in enumerate(samples):
            if not prompt or not reply:
                raise ValueError("Empty prompt or completion.")
            end = len(prompt) + len(reply)
            tokens[i, :end] = torch.tensor(prompt + reply)
            mask[i, len(prompt) - 1:end - 1] = True
        tokens = tokens.to(device)
        return cls(tokens[:, :-1], tokens[:, 1:], mask.to(device))

    def logp(self, model: MedhaTransformer) -> Tensor:
        """Do not let history likelihood or right padding influence a preference."""
        logits, _ = model(self.inputs)
        selected = F.log_softmax(logits.float(), dim=-1).gather(2, self.targets.unsqueeze(-1))
        return selected.squeeze(-1).masked_fill(~self.mask, 0)


def comparisons(rows: list[Pair], tokenizer: ByteBPETokenizer, model: MedhaTransformer) -> Responses:
    samples = []
    for row in rows:
        prefix = tokenizer.encode_chat(row.prompt, add_assistant_prompt=True)
        for text in (row.chosen, row.rejected):
            samples.append((prefix, [*tokenizer.encode(text), tokenizer.eos_token_id]))
    return Responses.pack(samples, tokenizer.pad_token_id, model.config.block_size, model.token_embedding.weight.device)


def pair_margin(logp: Tensor) -> Tensor:
    preferred, rejected = logp.sum(-1).view(-1, 2).unbind(-1)
    return preferred - rejected


def dpo_loss(logp: Tensor, reference: Tensor, beta: float) -> Tensor:
    """Use summed sequence likelihoods for both responses (Rafailov et al., eq. 7)."""
    return -F.logsigmoid(beta * (pair_margin(logp) - pair_margin(reference.detach()))).mean()


def group_loss(
    logp: Tensor, old: Tensor, reference: Tensor, rewards: Tensor, mask: Tensor, beta: float, clip: float = 0.2,
) -> Tensor:
    """One prompt per group. Average tokens within each completion before averaging completions."""
    advantage = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-8)
    ratio = (logp - old.detach()).exp()
    surrogate = torch.minimum(ratio * advantage[:, None], ratio.clamp(1 - clip, 1 + clip) * advantage[:, None])
    delta = reference.detach() - logp
    penalty = torch.expm1(delta) - delta
    per_token = (beta * penalty - surrogate).masked_fill(~mask, 0)
    return (per_token.sum(-1) / mask.sum(-1)).mean()


def extract(ids: list[int], tokenizer: ByteBPETokenizer) -> str | None:
    # EOS is mandatory. A truncated answer or an embedded special role cannot earn credit.
    if not ids or ids[-1] != tokenizer.eos_token_id or set(ids[:-1]).intersection(tokenizer.special_token_ids.values()):
        return None
    try:
        return b"".join(tokenizer.token_bytes(token) for token in ids[:-1]).decode("utf-8")
    except UnicodeDecodeError:
        return None


@torch.no_grad()
def sample_group(
    model: MedhaTransformer, tokenizer: ByteBPETokenizer, row: Pair, size: int, limit: int, *, greedy: bool = False,
) -> tuple[Responses, Tensor]:
    if row.evidence is None:
        raise ValueError("Online updates require a supported verifier.")
    device = model.token_embedding.weight.device
    prompt = tokenizer.encode_chat(row.prompt, add_assistant_prompt=True)
    if len(prompt) + limit > model.config.block_size:
        raise ValueError("Prompt and generation budget exceed the context window.")
    batch = torch.tensor([prompt] * size, device=device)
    # Unfiltered sampling matches the token likelihoods used in the importance ratio.
    generated = model.generate(batch, max_new_tokens=limit, temperature=1.0, top_k=1 if greedy else 0,
                               top_p=1.0, eos_token_id=tokenizer.eos_token_id)
    samples, scores = [], []
    for reply in generated[:, len(prompt):].tolist():
        if tokenizer.eos_token_id in reply:
            reply = reply[:reply.index(tokenizer.eos_token_id) + 1]
        samples.append((prompt, reply))
        text = extract(reply, tokenizer)
        scores.append(float(text is not None and row.evidence.accepts(text)))
    packed = Responses.pack(samples, tokenizer.pad_token_id, model.config.block_size, device)
    return packed, torch.tensor(scores, device=device)


def update(loss: Tensor, optimizer: torch.optim.Optimizer, model: MedhaTransformer) -> None:
    if not torch.isfinite(loss):
        raise ValueError("Non-finite post-training loss.")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def optimize(
    model: MedhaTransformer, tokenizer: ByteBPETokenizer, rows: list[Pair], method: str, *,
    steps: int, lr: float, seed: int, batch: int = 8, beta: float = 0.1, limit: int = 32, alignment: float = 0.0,
) -> dict:
    """Fine-tune on the supplied train partition. Never implicitly promote a checkpoint."""
    if (not rows or method not in ("sft", "dpo", "grpo") or min(steps, batch, limit) < 1
            or not math.isfinite(lr) or not math.isfinite(beta) or lr <= 0 or beta <= 0):
        raise ValueError("Invalid post-training settings.")
    if not math.isfinite(alignment) or alignment < 0 or (alignment and method != "sft"):
        raise ValueError("Only SFT supports nonnegative alignment weights.")
    if method == "grpo" and (batch < 2 or any(r.evidence is None for r in rows)):
        raise ValueError("GRPO needs at least two samples per prompt and checked observations.")
    # A malformed row must be rejected even when the random mini-batches
    # would have missed it. No model state changes until every row fits.
    for row in rows:
        if row.split != "train":
            raise ValueError("Training requires the train partition.")
        prefix = len(tokenizer.encode_chat(row.prompt, add_assistant_prompt=True))
        longest = max(len(tokenizer.encode(text)) for text in (row.chosen, row.rejected))
        if prefix + longest > model.config.block_size:
            raise ValueError("Preference exceeds model window.")
        if alignment and (prefix + longest > 512 or any(
                message["role"] not in {"system", "user", "assistant"} for message in row.prompt)):
            raise ValueError("Alignment needs short user and assistant conversations.")
        if method == "grpo" and (prefix + limit > model.config.block_size
                                 or len(tokenizer.encode(row.chosen)) + 1 > limit):
            raise ValueError("The rollout budget cannot represent the verified answer.")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = model.token_embedding.weight.device
    # Disable dropout in both policies. Evaluation mode still permits gradients.
    model.train(method == "sft")
    lexical = lexical_ids(tokenizer, device) if alignment else None
    reference = None
    if method != "sft":
        reference = MedhaTransformer(model.config).to(device)
        reference.load_state_dict(model.state_dict())
        reference.requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    updates = rewards = draws = mixed = 0
    for _ in range(steps):
        if method == "sft":
            examples = [r.transcript(r.chosen) for r in rng.choices(rows, k=batch)]
            inputs, labels, mask = chat_batch(tokenizer, examples, model.config.block_size)
            if lexical is None:
                _, loss = model(inputs.to(device), labels.to(device), loss_mask=mask.to(device))
            else:
                loss = aligned_loss(model, inputs.to(device), labels.to(device), mask.to(device), tokenizer,
                                    lexical, alignment)
            update(loss, optimizer, model)
        elif method == "dpo":
            pairs = comparisons(rng.choices(rows, k=batch), tokenizer, model)
            loss = dpo_loss(pairs.logp(model), pairs.logp(reference), beta)
            update(loss, optimizer, model)
        else:
            group, scores = sample_group(model, tokenizer, rng.choice(rows), batch, limit)
            rewards += int(scores.sum().item())
            draws += scores.numel()
            # Uniform rewards carry no preference information. In particular,
            # do not let optimizer momentum turn an all-failure group into a step.
            if scores.max() == scores.min():
                continue
            mixed += 1
            with torch.no_grad():
                old = group.logp(model)
                fixed = group.logp(reference)
            # Reuse the same rollout twice so clipping is active after the first step.
            for _epoch in range(2):
                loss = group_loss(group.logp(model), old, fixed, scores, group.mask, beta)
                update(loss, optimizer, model)
                updates += 1
            continue
        updates += 1
    model.eval()
    return {"method": method, "steps": steps, "updates": updates, "batch": batch, "lr": lr, "beta": beta,
            "seed": seed, "alignment": alignment, "max_tokens": limit, "samples": draws,
            "rewards": rewards, "mixed_groups": mixed}


@torch.no_grad()
def evaluate(model: MedhaTransformer, tokenizer: ByteBPETokenizer, rows: list[Pair], limit: int) -> dict:
    """Rank both alternatives and independently grade free generation on supported tasks."""
    model.eval()
    preferred = verified = tested = 0
    categories: dict[str, dict[str, int]] = {}
    for row in rows:
        pair = comparisons([row], tokenizer, model)
        preferred += int(pair_margin(pair.logp(model)).item() > 0)
        if row.evidence:
            _, score = sample_group(model, tokenizer, row, 1, limit, greedy=True)
            category = row.evidence.answer().get("status", row.evidence.operation)
            group = categories.setdefault(category, {"passed": 0, "total": 0})
            group["total"] += 1
            group["passed"] += int(score.item())
            verified += int(score.item())
            tested += 1
    return {"pairs": len(rows), "preferred": preferred, "graded": tested, "passed": verified, "categories": categories}


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--method", choices=("sft", "dpo", "grpo"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--alignment", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    sources = {"train": args.train, "validation": args.validation, "base": args.base}
    fingerprints = {name: file_hash(path) for name, path in sources.items()}
    splits = load_splits({"train": args.train, "validation": args.validation})
    # The split checks may take time. Do not evaluate a checkpoint swapped
    # after preflight, even if the original file is restored before export.
    model, tokenizer, loaded_digest = load_verified_checkpoint(args.base, torch.device(args.device))
    if loaded_digest != fingerprints["base"]:
        raise SystemExit("Parent checkpoint changed. Nothing published.")
    args.out.mkdir(parents=True, exist_ok=False)
    before = evaluate(model, tokenizer, splits["validation"], args.max_tokens)
    stats = optimize(model, tokenizer, splits["train"], args.method, steps=args.steps, lr=args.lr,
                     seed=args.seed, batch=args.batch, beta=args.beta, limit=args.max_tokens, alignment=args.alignment)
    after = evaluate(model, tokenizer, splits["validation"], args.max_tokens)
    if not stats["updates"]:
        raise SystemExit("No informative rollouts. Nothing published.")
    if {name: file_hash(path) for name, path in sources.items()} != fingerprints:
        raise SystemExit("Training inputs changed. Nothing published.")
    target = args.out / "candidate.pt"
    _publish(target, model, tokenizer, False, training={
        "inputs": fingerprints, "method": args.method, "seed": args.seed,
        "updates": stats["updates"], "tokenizer_version": tokenizer.version,
    })
    report = {"inputs": fingerprints, "device": args.device, "torch": str(torch.__version__), "training": stats,
              "before": before, "after": after, "candidate_sha256": file_hash(target)}
    with (args.out / "metrics.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
