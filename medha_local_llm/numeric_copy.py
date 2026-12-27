"""Optional training-only alignment for tasks that transcribe measured quantities."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from medha_local_llm.model import MedhaTransformer, _apply_rope
from medha_local_llm.tokenizer import ByteBPETokenizer


def decimal_ids(tokenizer: ByteBPETokenizer, device: torch.device) -> Tensor:
    """Allow complete decimal tokens only. Never match a UTF-8 fragment."""
    flags = []
    for i in range(tokenizer.vocab_size):
        raw = tokenizer.token_bytes(i, skip_special_tokens=True)
        flags.append(raw.decode("utf-8", errors="replace").isdecimal())
    return torch.tensor(flags, device=device, dtype=torch.bool)


def links(x: Tensor, y: Tensor, decimals: Tensor, tokenizer: ByteBPETokenizer) -> Tensor:
    """Identify earlier user digits that match the next supervised assistant ID."""
    ids = tokenizer.special_token_ids
    # The last contiguous block of IDs in the vocabulary is reserved for roles
    # and controls. Literal tag text can never enter this range.
    positions = torch.arange(x.size(1), device=x.device)
    markers = torch.where(x >= tokenizer.pad_token_id, positions, 0)
    role = x.gather(1, markers.cummax(dim=1).values)
    user = role.eq(ids["<user>"])
    answer = role.eq(ids["<assistant>"]) & y.ge(0) & decimals[y.clamp_min(0)]
    matching = x[:, None, :].eq(y[:, :, None])
    return (matching & answer[:, :, None] & user[:, None, :]).tril()


def aligned_loss(
    model: MedhaTransformer, inputs: Tensor, targets: Tensor, tokenizer: ByteBPETokenizer,
    decimals: Tensor, weight: float, *, supervised_only: bool = False,
) -> Tensor:
    """Train one final-layer head to attend to matching input numbers.

    Adapt the native draft's alignment experiment to the current RoPE and
    masked loss. The ordinary decoder and saved parameter layout stay intact.
    """
    if inputs.size(1) > 512:
        raise ValueError("Numeric alignment supports at most 512 input positions.")
    positives = links(inputs, targets, decimals, tokenizer)
    block = model.blocks[-1]
    hidden: list[Tensor] = []
    handle = block.attention_norm.register_forward_hook(lambda module, args, output: hidden.append(output))
    try:
        _, loss = model(inputs, targets, supervised_only=supervised_only)
    finally:
        handle.remove()
    assert loss is not None
    selected = positives.any(-1)
    if not selected.any():
        return loss
    attn = block.attention
    dim = attn.head_dim
    q = attn.q_proj(hidden[0])[..., :dim].unsqueeze(1)
    k = attn.k_proj(hidden[0])[..., :dim].unsqueeze(1)
    positions = torch.arange(inputs.size(1), device=inputs.device)
    # Score the very same positions and rotation as the decoder. The
    # shared cache also handles generation warmup and mixed precision.
    q, k = _apply_rope(q, k, *attn.rotary_cache.get(q, 0))
    scores = (q @ k.transpose(-2, -1)).squeeze(1).float() / math.sqrt(dim)
    logits = scores.masked_fill(positions[None, :] > positions[:, None], -torch.inf)[selected]
    # Repeated observations have several valid alignments. Reward their total mass.
    matches = logits.masked_fill(~positives[selected], -torch.inf)
    return loss + weight * (logits.logsumexp(-1) - matches.logsumexp(-1)).mean()
