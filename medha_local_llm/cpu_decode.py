"""Per-request full-depth CPU generation with shared rotary factors and bounded KV state."""

from __future__ import annotations
import torch
from torch import Tensor
from torch.nn import functional as F


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


class CPUDecoder:
    """Prefill once, then append one position at a time in the same request."""

    def __init__(self, model, batch: int, capacity: int):
        self.model = model
        cfg = model.config
        self.heads = cfg.n_heads
        self.groups = cfg.n_kv_heads
        self.dim = cfg.head_dim
        self.position = 0
        self.capacity = capacity
        self.plans = None
        self.choice = None
        positions = torch.arange(capacity, device="cpu", dtype=torch.float32)
        freq = 1.0 / (cfg.rotary_base ** (torch.arange(0, self.dim, 2, device="cpu").float() / self.dim))
        angles = torch.outer(positions, freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.cos, self.sin = angles.cos(), angles.sin()
        self.states = torch.empty(
            (model.cache_layers, 2, batch, self.groups, capacity, self.dim), dtype=torch.float32, device="cpu"
        )
        self.layers = []
        for block in model.cache_blocks():
            attn, ff = block.attention, block.feed_forward
            self.layers.append(
                (
                    block.attention_norm.weight,
                    attn.q_proj.weight,
                    attn.k_proj.weight,
                    attn.v_proj.weight,
                    attn.out_proj.weight,
                    block.feed_forward_norm.weight,
                    ff.gate_proj.weight,
                    ff.up_proj.weight,
                    ff.down_proj.weight,
                )
            )

    def __call__(self, history: Tensor) -> Tensor:
        start, end = self.position, history.size(1)
        if end > self.capacity or end <= start or (start and end != start + 1):
            raise ValueError("Expected prefill or one token within cache capacity.")
        net = self.model
        x = F.embedding(history[:, start:], net.token_embedding.weight)
        batch, length, width = x.shape
        q_shape = (batch, length, self.heads, self.dim)
        kv_shape = (batch, length, self.groups, self.dim)
        cos, sin = self.cos[start:end], self.sin[start:end]
        eps = net.config.rms_norm_eps
        for index, (an, q, k, v, out, fn, gate, up, down) in enumerate(self.layers):
            if net.retained is not None:
                if index == len(net.blocks) - len(net.retained.blocks):
                    shared = x
                elif index == len(net.blocks):
                    primary, x = x, shared
            h = F.rms_norm(x, (width,), an, eps)
            query = rotate(F.linear(h, q).view(q_shape).transpose(1, 2), cos, sin)
            keys, values = self.states[index].unbind()
            keys[:, :, start:end].copy_(rotate(F.linear(h, k).view(kv_shape).transpose(1, 2), cos, sin))
            values[:, :, start:end].copy_(F.linear(h, v).view(kv_shape).transpose(1, 2))
            # A single new query sees only occupied slots and needs no offset mask.
            attn = F.scaled_dot_product_attention(
                query,
                keys[:, :, :end].repeat_interleave(self.heads // self.groups, 1),
                values[:, :, :end].repeat_interleave(self.heads // self.groups, 1),
                is_causal=start == 0,
            )
            x = x + F.linear(attn.transpose(1, 2).reshape(batch, length, width), out)
            h = F.rms_norm(x, (width,), fn, eps)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)
        if net.retained is not None:
            if self.choice is None:
                self.choice = net.retained.route(history, end - 1)
            x = torch.where(self.choice, primary[:, -1:], x[:, -1:])
        self.position = end
        logits = net.lm_head(net.norm(x[:, -1:]))
        if net.word_pointer is not None:
            # Only trust role markers in the prompt, never generated role tokens.
            if self.plans is None:
                self.plans = [list(net.word_pointer.plans(row)) for row in history.tolist()]
            net.word_pointer.mix(logits, history, end - 1, prompt_plans=self.plans)
        return logits
