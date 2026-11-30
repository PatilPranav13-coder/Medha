"""Run the engineering starter on a chosen checkpoint or local endpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from backend.medha_brain import MedhaExperimentalBrain
from evals.capability.runner import make_brain
from evals.engineering.runner import evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", required=True, choices=("medha", "openai_compat", "stub"))
    parser.add_argument("--model", required=True, help="Endpoint tag, or a descriptive checkpoint label")
    parser.add_argument("--checkpoint", type=Path, help="Native model-only Medha export")
    parser.add_argument("--out", type=Path, required=True, help="JSON report path")
    args = parser.parse_args()
    if args.checkpoint is not None and args.brain != "medha":
        parser.error("--checkpoint requires --brain medha")
    brain = (MedhaExperimentalBrain(str(args.checkpoint)) if args.checkpoint
             else make_brain(args.brain, args.model))
    identity = {}
    if isinstance(brain, MedhaExperimentalBrain):
        if args.out.resolve() == brain.checkpoint.resolve():
            parser.error("--out must be different from the checkpoint")
        if not brain.checkpoint.is_file():
            parser.error("native checkpoint file does not exist")
        import torch

        with brain.checkpoint.open("rb") as stream:
            identity["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        identity["seed"] = 42
        torch.manual_seed(42)
    brain.warmup()
    report = evaluate(brain)
    report.update(brain=args.brain, model=args.model)
    report.update(identity)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['passed']}/{report['total']} passed. Wrote {args.out}")
    return 1 if report["outcomes"].get("provider_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
