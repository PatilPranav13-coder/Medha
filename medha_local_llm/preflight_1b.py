"""Validate a prepared Medha 1B corpus and CUDA memory floor without training."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from medha_local_llm.model import MedhaTransformer
from medha_local_llm.pretrain_1b import load_dataset
from medha_local_llm.research_1b import research_config

GIB = 1024 ** 3


def static_training_state_floor(parameter_count: int) -> dict[str, int]:
    """Lower bound for FP32 parameters, gradients and the two AdamW moments."""
    if type(parameter_count) is not int or parameter_count <= 0:
        raise ValueError("parameter_count must be a positive integer")
    components = {
        "parameters_fp32_bytes": parameter_count * 4,
        "gradients_fp32_bytes": parameter_count * 4,
        "adamw_moments_fp32_bytes": parameter_count * 8,
    }
    components["total_static_floor_bytes"] = sum(components.values())
    return components


def _cuda_info(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"available": False, "reason": "The 1B research preset requires CUDA."}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "PyTorch reports that CUDA is unavailable."}
    properties = torch.cuda.get_device_properties(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "available": True,
        "name": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "free_memory_bytes": int(free_bytes),
        "total_memory_bytes": int(total_bytes),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def preflight(
    data: Path,
    *,
    sequence: int = 512,
    micro_batch: int = 1,
    accumulate: int = 8,
    device_name: str = "cuda",
    bf16: bool = False,
) -> dict[str, Any]:
    """Return a review report; this function never allocates model weights or trains."""
    if min(sequence, micro_batch, accumulate) < 1:
        raise ValueError("sequence, micro_batch and accumulate must be positive")
    try:
        device = torch.device(device_name)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid device {device_name!r}") from exc
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("The 1B preflight supports only CPU diagnostics or a CUDA device.")

    root = Path(data)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("The prepared corpus path must be an existing, non-symlink directory.")

    try:
        tokenizer, datasets, dataset_fingerprint = load_dataset(root, sequence)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Prepared corpus validation failed: {exc}") from exc

    config = research_config()
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"The 1B preset requires a {config.vocab_size}-token Medha tokenizer; "
            f"the prepared corpus has {tokenizer.vocab_size} tokens."
        )
    if sequence > config.block_size:
        raise ValueError(f"Sequence length exceeds the 1B context limit of {config.block_size}.")

    # Meta tensors report the exact architecture parameter count without allocating weights.
    with torch.device("meta"):
        model = MedhaTransformer(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model
    memory_floor = static_training_state_floor(parameter_count)

    blockers: list[str] = []
    warnings = [
        "This is a lower bound only: activation tensors, CUDA context, kernels, temporary workspaces, "
        "allocator fragmentation and checkpoint I/O are excluded.",
        "A passing static memory check is not a fit guarantee. Run a short, monitored pilot before "
        "increasing steps, context length or batch size.",
        "BF16 autocast does not reduce this trainer's FP32 parameter, gradient and AdamW-state floor.",
        "This preflight verifies token files and hardware visibility; it does not validate scientific "
        "content quality, licence decisions, convergence or model capability.",
    ]

    try:
        hardware = _cuda_info(device)
    except (RuntimeError, AssertionError, ValueError) as exc:
        hardware = {"available": False, "reason": f"CUDA probe failed: {type(exc).__name__}: {exc}"}

    if device.type != "cuda":
        blockers.append("The 1B research trainer requires a CUDA device; CPU is reserved for the tiny smoke preset.")
    elif not hardware.get("available"):
        blockers.append(str(hardware.get("reason", "CUDA device information is unavailable.")))
    else:
        if bf16 and not hardware["bf16_supported"]:
            blockers.append("BF16 was requested, but the selected CUDA device does not report BF16 support.")
        free_bytes = hardware["free_memory_bytes"]
        if free_bytes < memory_floor["total_static_floor_bytes"]:
            blockers.append(
                "Free GPU memory is below the static FP32 parameter/gradient/AdamW-state floor."
            )

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0.0",
        "preflight_status": "BLOCKED" if blockers else "REVIEW_REQUIRED",
        "static_preflight_passed": not blockers,
        "training_started": False,
        "blockers": blockers,
        "warnings": warnings,
        "model": {
            "variant": "medha-research-1b-scratch",
            "parameter_count": parameter_count,
            "config": asdict(config),
            "initialization": "random",
        },
        "dataset": {
            "path": str(root.resolve()),
            "manifest_sha256": dataset_fingerprint,
            "tokenizer_sha256": manifest["tokenizer_sha256"],
            "vocab_size": tokenizer.vocab_size,
            "train_tokens": int(datasets["train"].numel()),
            "validation_tokens": int(datasets["validation"].numel()),
            "train_sha256": manifest["splits"]["train"]["sha256"],
            "validation_sha256": manifest["splits"]["validation"]["sha256"],
            "integrity": "verified",
        },
        "training_plan": {
            "device": str(device),
            "bf16_autocast": bool(bf16),
            "sequence": sequence,
            "micro_batch": micro_batch,
            "gradient_accumulation": accumulate,
            "tokens_per_optimizer_step": sequence * micro_batch * accumulate,
            "single_device_only": True,
        },
        "static_memory_floor": {
            **memory_floor,
            "gib": round(memory_floor["total_static_floor_bytes"] / GIB, 3),
            "components_gib": {
                key.removesuffix("_bytes"): round(value / GIB, 3)
                for key, value in memory_floor.items()
                if key.endswith("_bytes") and key != "total_static_floor_bytes"
            },
        },
        "hardware": {
            **hardware,
            "free_memory_gib": round(hardware["free_memory_bytes"] / GIB, 3)
            if hardware.get("available") else None,
            "total_memory_gib": round(hardware["total_memory_bytes"] / GIB, 3)
            if hardware.get("available") else None,
        },
        "acceptance_boundary": (
            "No static blocker was detected; an owner must review corpus rights/content and run a short "
            "monitored CUDA pilot. This report does not authorize a long training job."
            if not blockers else
            "Do not start the 1B run until every blocker is resolved."
        ),
    }
    return report


def write_new_report(path: Path, report: dict[str, Any]) -> None:
    """Create a JSON report without replacing an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def parser() -> argparse.ArgumentParser:
    output = argparse.ArgumentParser(description=__doc__)
    output.add_argument("--data", type=Path, required=True, help="Prepared Medha token-stream directory")
    output.add_argument("--sequence", type=int, default=512)
    output.add_argument("--micro-batch", type=int, default=1)
    output.add_argument("--accumulate", type=int, default=8)
    output.add_argument("--device", default="cuda")
    output.add_argument("--bf16", action="store_true")
    output.add_argument("--out", type=Path, help="Optional new JSON report path; existing files are never overwritten")
    return output


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        report = preflight(
            args.data,
            sequence=args.sequence,
            micro_batch=args.micro_batch,
            accumulate=args.accumulate,
            device_name=args.device,
            bf16=args.bf16,
        )
        if args.out is not None:
            write_new_report(args.out, report)
    except (OSError, ValueError, json.JSONDecodeError, FileExistsError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["static_preflight_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
