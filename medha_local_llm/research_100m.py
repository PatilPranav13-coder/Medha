"""Describe the 100M-class model and prepare small local pipeline fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from array import array
from dataclasses import asdict
from pathlib import Path

import torch

from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint
from medha_local_llm.phase1_data import questions
from medha_local_llm.retain_data import flatten, practice
from medha_local_llm.train import check_splits


def config_100m() -> ModelConfig:
    """Keep Nivo's tokenizer and 100 layers, widen each hidden state to 300."""
    return ModelConfig(
        vocab_size=8192,
        n_layers=100,
        n_embed=300,
        n_heads=10,
        n_kv_heads=2,
        block_size=2048,
        tie_embeddings=True,
        dropout=0.0,
    )


def describe() -> dict:
    cfg = config_100m()
    with torch.device("meta"):
        model = MedhaTransformer(cfg)
    count = sum(p.numel() for p in model.parameters())
    return dict(
        variant="research-100m",
        config=asdict(cfg),
        parameters=count,
        fp32_weight_bytes=count * 4,
        fp32_adamw_with_gradients_bytes=count * 16,
    )


def prepare_smoke(parent: Path, out: Path) -> dict:
    """Reuse just the v3 vocabulary. Write native pretrainer streams for a smoke test."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    _, tok = load_checkpoint(parent, "cpu")
    if tok.version != 3 or tok.vocab_size != config_100m().vocab_size:
        raise ValueError("Use an 8192-entry v3 tokenizer.")
    groups, legacy, valid = practice()
    rows = flatten(groups) + flatten(legacy) + flatten(questions("train"))
    valid = valid + flatten(questions("validation"))
    check_splits(rows, valid)
    check_splits(rows + valid, flatten(questions("test")))
    data = json.dumps(tok.state(), separators=(",", ":")).encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / "tokenizer.json").write_bytes(data)
    manifest = {
        "format": "medha-token-stream-i16le-v1",
        "vocab_size": tok.vocab_size,
        "tokenizer_sha256": hashlib.sha256(data).hexdigest(),
        "splits": {},
        "source": "project synthetic smoke fixture",
    }
    for split, batch in (("train", rows), ("validation", valid)):
        stream = array("h")
        for row in batch:
            stream.extend(tok.encode_chat(row))
        if sys.byteorder != "little":
            stream.byteswap()
        raw = stream.tobytes()
        (out / (split + ".bin")).write_bytes(raw)
        manifest["splits"][split] = {
            "tokens": len(stream),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "documents": len(batch),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.prepare_from) != bool(args.out):
        parser.error("Supply --prepare-from and --out together.")
    result = describe()
    if args.out:
        result["fixture"] = prepare_smoke(args.prepare_from, args.out)
    print(json.dumps(result, indent=2))
