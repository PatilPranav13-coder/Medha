"""Describe and verify Nivaru's from-scratch 1B-class architecture without allocating weights."""
from __future__ import annotations

import json
from dataclasses import asdict

import torch

try:
    from .model import MedhaTransformer, ModelConfig
except ImportError:  # Support unittest discovery from the model folder.
    from model import MedhaTransformer, ModelConfig


def research_config() -> ModelConfig:
    """Native preset shared by the pretrainer and the parameter report."""
    return ModelConfig(
        vocab_size=32768, block_size=4096, n_embed=1536, n_heads=12,
        n_kv_heads=4, n_layers=38, dropout=0.0, tie_embeddings=True,
    )


def describe() -> dict:
    config = research_config()
    with torch.device("meta"):
        model = MedhaTransformer(config)
    return {
        "variant": "medha-research-1b-scratch",
        "config": asdict(config),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "status": "architecture_only_no_trained_weights",
    }


if __name__ == "__main__":
    print(json.dumps(describe(), indent=2))
