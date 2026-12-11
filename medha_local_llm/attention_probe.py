"""Check the native attention path with Medha 1T head geometry and no checkpoint."""
from __future__ import annotations

import argparse
import json

import torch
from torch.nn import functional as F

try:
    from .model import grouped_attention
    from .research_1t import trillion_config
except ImportError:  # Allow the model directory's standalone test discovery.
    from model import grouped_attention
    from research_1t import trillion_config


@torch.inference_mode()
def run_probe(device: torch.device, dtype: torch.dtype, tokens: int, tp: int) -> dict:
    config = trillion_config()
    if not 4 <= tokens <= config.block_size:
        raise ValueError(f"Use a context between 4 and {config.block_size} tokens.")
    if tp < 1 or config.n_heads % tp or config.n_kv_heads % tp:
        raise ValueError("Tensor parallelism must divide both head counts.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device does not support BF16.")
    query_heads, kv_heads = config.n_heads // tp, config.n_kv_heads // tp
    generator = torch.Generator(device=device).manual_seed(97)

    def make(heads: int) -> torch.Tensor:
        return torch.randn((1, tokens, heads, config.head_dim), dtype=dtype,
                           device=device, generator=generator).transpose(1, 2)

    q, k, v = make(query_heads), make(kv_heads), make(kv_heads)
    repeats = query_heads // kv_heads
    key_positions = torch.arange(tokens, device=device)
    checks = []
    rtol, atol = (0.02, 0.003) if dtype == torch.bfloat16 else (1e-4, 1e-5)
    for name, past in (("prefill", 0), ("cached_chunk", tokens - 3), ("cached_token", tokens - 1)):
        queries = q[:, :, past:, :]
        actual = grouped_attention(queries, k, v, past)
        # The reference represents the mask explicitly, even for a one-token
        # continuation where every key is visible.
        mask = key_positions <= key_positions[past:, None]
        expected = F.scaled_dot_product_attention(
            queries, k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1), attn_mask=mask,
        )
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=lambda detail: f"{name}: {detail}")
        checks.append({"case": name, "max_absolute_error": (actual.float() - expected.float()).abs().max().item()})
    return {
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__), "dtype": str(dtype), "tokens": tokens, "tensor_parallel": tp,
        "query_heads_per_rank": query_heads, "kv_heads_per_rank": kv_heads, "head_dim": config.head_dim,
        "rtol": rtol, "atol": atol, "checks": checks,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    cli.add_argument("--tokens", type=int, default=4096)
    cli.add_argument("--tp", type=int, default=8)
    args = cli.parse_args()
    try:
        report = run_probe(torch.device(args.device), getattr(torch, args.dtype), args.tokens, args.tp)
    except (ValueError, RuntimeError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
