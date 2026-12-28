"""Compare both full-depth CPU paths on the same checkpoint."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from medha_local_llm import remember
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest


@torch.inference_mode()
def measure(path: Path, repeats: int = 3, tokens: int = 16) -> dict:
    net, vocab = load_checkpoint(path, "cpu")
    if len(net.blocks) != 100 or not hasattr(torch.nn.functional, "rms_norm"):
        raise ValueError("This benchmark requires a 100-layer checkpoint and a recent CPU PyTorch.")
    if repeats < 1 or tokens < 1:
        raise ValueError("Use positive trials and generation length.")
    prompts = {
        lang: torch.tensor([vocab.encode_chat(rows[0][:-1], add_assistant_prompt=True)])
        for lang, rows in remember.conversations("validation").items()
    }
    samples = {
        name: {"prompt_tokens": x.size(1), "standard_ms": [], "optimized_ms": []} for name, x in prompts.items()
    }
    for fast in (False, True):
        net.generate(next(iter(prompts.values())), tokens, top_k=1, fast_cpu=fast)
    for trial in range(repeats):
        for i, (lang, x) in enumerate(prompts.items()):
            answers = []
            # Alternate order to balance thermal drift and cache effects.
            for fast in (False, True) if (i + trial) % 2 else (True, False):
                start = time.perf_counter()
                y = net.generate(x, tokens, top_k=1, fast_cpu=fast)
                elapsed = (time.perf_counter() - start) * 1000
                if y.size(1) != x.size(1) + tokens:
                    raise ValueError("Context window too small for a fixed-length trial.")
                samples[lang]["optimized_ms" if fast else "standard_ms"].append(elapsed)
                answers.append(y)
            if not torch.equal(*answers):
                raise ValueError("Optimized greedy sequence differs from the standard path.")
    times = {
        k: statistics.median(value for group in samples.values() for value in group[k])
        for k in ("standard_ms", "optimized_ms")
    }
    return {
        "sha256": digest(path),
        "depth": len(net.blocks),
        "tokens": tokens,
        "trials": samples,
        "matched_pairs": len(samples) * repeats,
        "median": times,
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "speedup": times["standard_ms"] / times["optimized_ms"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(measure(args.checkpoint, args.repeats), indent=2))
