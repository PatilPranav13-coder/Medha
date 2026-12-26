"""Optional training-only alignment between answer tokens and preceding evidence."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from medha_local_llm.model import MedhaTransformer, _apply_rope
from medha_local_llm.tokenizer import ByteBPETokenizer


def lexical_ids(tokenizer: ByteBPETokenizer, device: torch.device) -> Tensor:
    """Exclude role markers, whitespace, punctuation and partial UTF-8 bytes."""
    values = []
    for token in range(tokenizer.vocab_size):
        raw = tokenizer.token_bytes(token, skip_special_tokens=True)
        try:
            values.append(raw.decode("utf-8").strip().isalnum())
        except UnicodeDecodeError:
            values.append(False)
    return torch.tensor(values, device=device, dtype=torch.bool)


def links(inputs: Tensor, targets: Tensor, mask: Tensor, lexical: Tensor, user: int, assistant: int) -> Tensor:
    """For the final answer only, accept every occurrence in the last question."""
    positions = torch.arange(inputs.size(1), device=inputs.device)
    start = torch.where(inputs == user, positions, -1).amax(dim=1, keepdim=True)
    stop = torch.where(inputs == assistant, positions, -1).amax(dim=1, keepdim=True)
    source = (positions > start) & (positions < stop) & (start >= 0)
    answer = mask & lexical[targets] & (positions >= stop)
    return (inputs[:, None, :] == targets[:, :, None]) & source[:, None, :] & answer[:, :, None]


def aligned_loss(
    model: MedhaTransformer, inputs: Tensor, targets: Tensor, mask: Tensor, tokenizer: ByteBPETokenizer,
    lexical: Tensor, weight: float,
) -> Tensor:
    """Teach one last-layer query head to find copyable words, without an inference-time pointer."""
    if inputs.size(1) > 512:
        raise ValueError("Alignment is limited to 512 training positions.")
    specials = tokenizer.special_token_ids
    positives = links(inputs, targets, mask, lexical, specials["<user>"], specials["<assistant>"])
    block = model.blocks[-1]
    hidden: list[Tensor] = []
    # Recompute one head's logits to preserve the native fused attention path and checkpoint format.
    handle = block.attention_norm.register_forward_hook(lambda module, args, output: hidden.append(output))
    try:
        _, loss = model(inputs, targets, loss_mask=mask)
    finally:
        handle.remove()
    selected = positives.any(-1)
    if not selected.any():
        return loss
    attn = block.attention
    dim = attn.head_dim
    q = attn.q_proj(hidden[0])[..., :dim].unsqueeze(1)
    k = attn.k_proj(hidden[0])[..., :dim].unsqueeze(1)
    q, k = _apply_rope(q, k, *attn.rotary_cache.get(q, 0))
    scores = (q @ k.transpose(-2, -1)).squeeze(1).float() / math.sqrt(dim)
    causal = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    logits = causal[selected]
    matching = logits.masked_fill(~positives[selected], -torch.inf)
    return loss + weight * (logits.logsumexp(-1) - matching.logsumexp(-1)).mean()
