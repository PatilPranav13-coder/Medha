"""Training-only supervision for binding a requested specimen to its supporting rows."""
from __future__ import annotations

import json
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from medha_local_llm.model import MedhaTransformer, _apply_rope
from medha_local_llm.preferences import Pair
from medha_local_llm.tokenizer import ByteBPETokenizer


def source_positions(rows: list[Pair], tok: ByteBPETokenizer, inputs: Tensor) -> Tensor:
    """Locate the query and two name/value targets by encoding verified spans.

    A nonmatching source points to the user marker. This gives each head a
    learnable null choice, including on questions with no matching observation.
    """
    if inputs.ndim != 2 or inputs.size(0) != len(rows) or not rows:
        raise ValueError("Expected one input per example.")
    results = []
    for pair, tokens in zip(rows, inputs.tolist(), strict=True):
        data = pair.evidence
        if pair.split != "train" or data is None or len(data.readings) != 2:
            raise ValueError("Source supervision requires checked training measurements.")
        intro, _, table = pair.prompt[-1]["content"].partition("\n")
        if table != data.table() or not data.accepts(pair.chosen):
            raise ValueError("Evidence differs from the training prompt or label.")
        prefix = tok.encode_chat(pair.prompt, add_assistant_prompt=True)
        if tokens[:len(prefix)] != prefix:
            raise ValueError("Training batch and source positions disagree.")
        marker = len(prefix) - len(tok.encode(pair.prompt[-1]["content"])) - 2
        if prefix[marker] != tok.special_token_ids["<user>"]:
            raise ValueError("Final user marker required.")
        query = len(prefix) - 2
        names, values = [], []
        text = intro
        for i, (name, value) in enumerate(data.readings, 1):
            text += f"\n[{i}] {name}"
            names.append(marker + len(tok.encode(text)) if name == data.target else marker)
            text += f" {value}"
            values.append(marker + len(tok.encode(text)) if name == data.target else marker)
            text += " " + data.unit
        results.append([query, *names, *values])
    return torch.tensor(results, device=inputs.device)


def field_positions(rows: list[Pair], tok: ByteBPETokenizer, inputs: Tensor, targets: Tensor) -> Tensor:
    """Find the positions predicting a directly observed value and its unit in the training label.

    A calculated difference cannot be copied from an observation. Only supervise
    its unit. A status response has no observed fields.
    """
    anchors = source_positions(rows, tok, inputs)
    if targets.shape != inputs.shape:
        raise ValueError("Expected aligned next-token labels.")
    result = torch.full((len(rows), 2, 2), -1, device=inputs.device, dtype=torch.long)
    for i, row in enumerate(rows):
        data = row.evidence
        if data is None:
            raise ValueError("Evidence required.")
        expected = data.answer()
        if "status" in expected:
            continue
        if json.dumps(expected, separators=(",", ":")) != row.chosen:
            raise ValueError("Field supervision requires canonical measurement JSON.")
        start = int(anchors[i, 0]) + 1  # Last user token followed by the assistant marker.
        chosen = expected["sources"][0] - 1
        value_index = int(anchors[i, 3 + chosen])
        for field, text, prefix, key in (
            (0, str(expected["value"]), '{"value":', value_index),
            (1, data.unit, row.chosen.split('"unit":"')[0] + '"unit":"',
             value_index + len(tok.encode(" " + data.unit))),
        ):
            if field == 0 and data.operation != "read":
                continue
            ids = tok.encode(text)
            query = start + len(tok.encode(prefix))
            if (len(ids) != 1 or not 0 <= key < start <= query < inputs.size(1)
                    or targets[i, query].item() != ids[0] or inputs[i, key].item() != ids[0]):
                raise ValueError("Field supervision requires aligned single-token readings and units.")
            result[i, field, 0] = query
            result[i, field, 1] = key
    return result


def field_loss(model: MedhaTransformer, states: Tensor, fields: Tensor, predictions: Tensor,
               targets: Tensor, mask: Tensor) -> Tensor:
    """Align the last block with checked source tokens and upweight their next-token likelihood."""
    if fields.shape != (targets.size(0), 2, 2) or fields.dtype != torch.long:
        raise ValueError("Invalid field coordinates.")
    if ((fields < -1) | (fields >= targets.size(1))).any() or (fields == -1).any(-1).ne((fields == -1).all(-1)).any():
        raise ValueError("Field outside training sequence.")
    batch, head = torch.where(fields[:, :, 0] >= 0)
    if not batch.numel():
        return predictions.new_zeros(())
    query, key = fields[batch, head].unbind(-1)
    if (key >= query).any() or not mask[batch, query].all() or mask[batch, key].any():
        raise ValueError("Field targets must refer to preceding evidence.")
    attn = model.blocks[-1].attention
    dim = attn.head_dim
    group = attn.n_heads // attn.n_kv_heads
    q = attn.q_proj(states).view(*targets.shape, attn.n_heads, dim)[:, :, (0, group)].transpose(1, 2)
    k = attn.k_proj(states).view(*targets.shape, attn.n_kv_heads, dim)[:, :, :2].transpose(1, 2)
    q, k = _apply_rope(q, k, *attn.rotary_cache.get(q, 0))
    logits = (k[batch, head] * q[batch, head, query].unsqueeze(1)).sum(-1).float() / math.sqrt(dim)
    logits = logits.masked_fill(torch.arange(targets.size(1), device=states.device) > query[:, None], -torch.inf)
    copy = F.cross_entropy(logits, key)
    token = F.cross_entropy(predictions[batch, query].float(), targets[batch, query])
    return copy + 0.5 * token


def source_loss(model: MedhaTransformer, inputs: Tensor, targets: Tensor, mask: Tensor,
                positions: Tensor, strength: float, *, fields: Tensor | None = None) -> Tensor:
    """Teach two independent heads where to look. No weights or hooks are added to inference."""
    if not math.isfinite(strength) or strength <= 0 or len(model.blocks) < 3 or model.config.n_kv_heads < 2:
        raise ValueError("Expected positive strength, three blocks and at least two KV heads.")
    if inputs.ndim != 2 or positions.shape != (inputs.size(0), 5) or positions.dtype != torch.long:
        raise ValueError("Invalid source positions.")
    query = positions[:, 0]
    if (query >= inputs.size(1)).any() or (positions < 0).any() or (positions[:, 1:] >= query[:, None]).any():
        raise ValueError("Support must precede the query.")

    # Preserve the decoder's fused attention path. Recompute just two query
    # rows per example, with the same grouping, rotary positions and causal mask.
    hidden: list[Tensor] = []
    blocks = list(model.blocks[:2])
    if fields is not None:
        blocks.append(model.blocks[-1])
    hooks = [block.attention_norm.register_forward_hook(lambda _m, _a, out: hidden.append(out))
             for block in blocks]
    try:
        predictions, loss = model(inputs, targets, loss_mask=mask)
    finally:
        for hook in hooks:
            hook.remove()
    batch = torch.arange(inputs.size(0), device=inputs.device)
    future = torch.arange(inputs.size(1), device=inputs.device)[None, :] > query[:, None]
    for index, states in enumerate(hidden[:2]):
        attention = model.blocks[index].attention
        dim = attention.head_dim
        group = attention.n_heads // attention.n_kv_heads
        q = attention.q_proj(states).view(*inputs.shape, attention.n_heads, dim)[:, :, (0, group)].transpose(1, 2)
        k = attention.k_proj(states).view(*inputs.shape, attention.n_kv_heads, dim)[:, :, :2].transpose(1, 2)
        q, k = _apply_rope(q, k, *attention.rotary_cache.get(q, 0))
        logits = (k * q[batch, :, query, :].unsqueeze(2)).sum(-1).float() / math.sqrt(dim)
        logits = logits.masked_fill(future[:, None, :], -torch.inf)
        expected = positions[:, 1 + 2 * index:3 + 2 * index]
        loss = loss + strength * F.cross_entropy(logits.flatten(0, 1), expected.flatten())
    if fields is not None:
        loss = loss + strength * field_loss(model, hidden[-1], fields, predictions, targets, mask)
    return loss
