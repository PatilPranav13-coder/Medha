"""Train a small native App Developer specialist on original offline boundary tasks.

The model writes the complete JSON submission. Scoring interprets only a tiny
grammar of side-effect-free comparisons. Never run candidate code on this host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import operator
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from medha_local_llm.coding_pilot import prefix, supervised_batch
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer

VERSION = "1"
SEED = 413
LANGUAGES = {"Python": "validation.py", "TypeScript": "validation.ts"}
COMPARISONS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
MAX_OUTPUT_TOKENS = 72


@dataclass(frozen=True)
class Request:
    language: str
    low: int
    high: int
    include_low: bool
    include_high: bool
    repair: bool
    wording: int

    @property
    def path(self) -> str:
        return LANGUAGES[self.language]

    def condition(self, broken: bool = False) -> str:
        # Alternate the buggy endpoint so repairing one boundary at the expense
        # of the other does not work.
        corrupt_low = broken and (self.low + self.high) % 2 == 0
        lower = ">=" if self.include_low != corrupt_low else ">"
        upper = "<=" if self.include_high != (broken and not corrupt_low) else "<"
        join = "and" if self.language == "Python" else "&&"
        return f"value {lower} {self.low} {join} value {upper} {self.high}"

    @property
    def prompt(self) -> str:
        lower = "at least" if self.include_low else "above"
        upper = "at most" if self.include_high else "below"
        spec = f"{lower} {self.low} and {upper} {self.high}"
        action = "Repair" if self.repair else "Write"
        bug = f" Wrong condition: {self.condition(broken=True)}." if self.repair else ""
        templates = (
            f"{action} accepts(value) in {self.language}.{bug} Accept integers {spec}.",
            f"{action} the {self.language} validator.{bug} accepts(value) should allow integers {spec}.",
            f"In {self.language}, {action} accepts(value).{bug} Allow integers {spec}.",
            # This word order is reserved for the out-of-template evaluation.
            f"{action} accepts(value).{bug} In {self.language}, accept integers {spec}.",
            # Teach the model to read a language constraint even after code.
            f"{action} the validator.{bug} Use {self.language}. Allow integers {spec}.",
            f"{action} accepts(value) for integers {spec}.{bug} Write in {self.language}.",
            f"{action} the validator.{bug} The {self.language} function should allow integers {spec}.",
        )
        return templates[self.wording]

    @property
    def answer(self) -> str:
        if self.language == "Python":
            code = f"def accepts(value):\n    return {self.condition()}\n"
        else:
            code = f"export function accepts(value: number): boolean {{ return {self.condition()}; }}\n"
        return json.dumps({"files": {self.path: code}, "summary": "Validate the range.", "issues": []},
                          separators=(",", ":"))


def examples() -> tuple[list[Request], list[Request]]:
    train, evaluation = [], []
    for low in range(5):
        for high in range(6, 11):
            # Split before generating languages, bug variants and wording. No
            # version of a held-out interval may contribute to the BPE either.
            held_out = (2 * low + high) % 5 == 0
            for left in (True, False):
                for right in (True, False):
                    for language in LANGUAGES:
                        for repair in (False, True):
                            for wording in ((0, 3) if held_out else (0, 1, 2)):
                                item = Request(language, low, high, left, right, repair, wording)
                                (evaluation if held_out else train).append(item)
    return train, evaluation


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def check(request: Request, text: str) -> str:
    """Recognise only the complete owned module and test its integer behavior."""
    if len(text) > 600:
        return "envelope"
    try:
        submission = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return "envelope"
    if (not isinstance(submission, dict) or set(submission) != {"files", "summary", "issues"}
            or not isinstance(submission["summary"], str) or not submission["summary"].strip()
            or submission["issues"] != [] or not isinstance(submission["files"], dict)
            or set(submission["files"]) != {request.path}):
        return "envelope"
    code = submission["files"][request.path]
    if request.language == "Python":
        grammar = r"def accepts\(value\):\n    return value (>=?) ([0-9]{1,2}) and value (<=?) ([0-9]{1,2})\n"
    else:
        grammar = (r"export function accepts\(value: number\): boolean \{ return "
                   r"value (>=?) ([0-9]{1,2}) && value (<=?) ([0-9]{1,2}); \}\n")
    match = re.fullmatch(grammar, code) if isinstance(code, str) else None
    if not match:
        return "syntax"
    left, low, right, high = match.groups()
    if low != str(int(low)) or high != str(int(high)):
        return "syntax"
    expected = range(request.low + int(not request.include_low), request.high + int(request.include_high))
    # Exhaust the supported literals, including a value outside either extreme.
    for value in range(-1, 101):
        actual = COMPARISONS[left](value, int(low)) and COMPARISONS[right](value, int(high))
        if actual != (value in expected):
            return "behavior"
    return "pass"


@torch.inference_mode()
def evaluate(model: MedhaTransformer, tokenizer: ByteBPETokenizer, requests: list[Request]) -> list[dict]:
    """Group equal-length prompts to batch decode without attention to padding."""
    by_length: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    for index, request in enumerate(requests):
        prompt = prefix(tokenizer, request)
        if len(prompt) + MAX_OUTPUT_TOKENS > model.config.block_size:
            raise ValueError("Insufficient context for a full evaluation response")
        by_length[len(prompt)].append((index, prompt))

    model.eval()
    predictions: list[dict] = [{} for _ in requests]
    for length, group in by_length.items():
        batch = torch.tensor([prompt for _, prompt in group])
        generated = model.generate(batch, MAX_OUTPUT_TOKENS, top_k=1, temperature=1.0, top_p=1.0,
                                   eos_token_id=tokenizer.eos_token_id)
        for (index, _), row in zip(group, generated):
            tokens = row[length:].tolist()
            stopped = tokenizer.eos_token_id in tokens
            if stopped:
                tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
            output = tokenizer.decode(tokens)
            status = check(requests[index], output) if stopped else "truncated"
            predictions[index] = {"case": index, "status": status, "tokens": len(tokens), "output": output}
    return predictions


def summarize(requests: list[Request], predictions: list[dict]) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for request, row in zip(requests, predictions, strict=True):
        for key in ("all", request.language, "repair" if request.repair else "generate",
                    "novel_wording" if request.wording == 3 else "familiar_wording"):
            stats = counts.setdefault(key, {"passed": 0, "total": 0})
            stats["total"] += 1
            stats["passed"] += int(row["status"] == "pass")
    return counts


def _write(path: Path, payload: Any) -> str:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def varied_training(training: list[Request]) -> list[Request]:
    return training + [
        Request(t.language, t.low, t.high, t.include_low, t.include_high, t.repair, wording)
        for t in training if t.wording == 0 for wording in (4, 5, 6)
    ]


def train(output: Path, steps: int = 1800, *, adapt_steps: int = 0) -> dict:
    if not 1 <= steps <= 5000:
        raise ValueError("Use between 1 and 5000 training steps")
    output.mkdir(parents=True, exist_ok=False)
    training, evaluation = examples()
    if not 0 <= adapt_steps <= 1500:
        raise ValueError("Use at most 1500 additional adaptation steps.")
    original = training
    if adapt_steps:
        training = varied_training(original)
    if {(t.low, t.high) for t in training}.intersection((t.low, t.high) for t in evaluation):
        raise ValueError("Training and evaluation intervals overlap")
    if any(check(t, t.answer) != "pass" for t in training + evaluation):
        raise ValueError("An original reference submission failed the independent checker")
    fixture_hash = _write(output / "original.json", {
        name: [{**asdict(t), "prompt": t.prompt, "answer": t.answer} for t in tasks]
        for name, tasks in (("training", training), ("evaluation", evaluation))
    })
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        # Fit the vocabulary to training texts only. Deduplicate repeated files.
        texts = sorted({text for t in original for text in (t.prompt, t.answer)})
        tokenizer = ByteBPETokenizer.train(texts, vocab_size=512)
        config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=160, n_embed=64, n_heads=4,
                             n_kv_heads=2, n_layers=3, dropout=0.0)
        model = MedhaTransformer(config)
        inputs, targets = supervised_batch(tokenizer, original)
        batch_size, learning_rate = 12, 0.002
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        # Baseline decoding must not change the training sampler.
        generator = torch.Generator().manual_seed(SEED + 1)
        before = evaluate(model, tokenizer, evaluation)
        print(f"Random baseline: {summarize(evaluation, before)['all']}", flush=True)
        model.train()
        started = time.monotonic()
        control = None
        for step in range(1, steps + adapt_steps + 1):
            if step == steps + 1:
                # Preserve the original training path, vocabulary and held-out split.
                control = evaluate(model, tokenizer, evaluation)
                model.train()
                inputs, targets = supervised_batch(tokenizer, training)
                if inputs.shape[1] > config.block_size:
                    raise ValueError("Adaptation examples exceed the context window.")
                optimizer.param_groups[0]["lr"] = learning_rate / 4
            indices = torch.randint(len(inputs), (batch_size,), generator=generator)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs[indices])
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets[indices].flatten(), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 300 == 0:
                print(f"Training step {step}, batch loss {loss.item():.5f}", flush=True)
        elapsed = time.monotonic() - started

        provenance = {
            "adapt_steps": adapt_steps, "adapt_lr": learning_rate / 4 if adapt_steps else None,
            "version": VERSION, "scope": "original synthetic integer validation and boundary repairs",
            "external_examples": 0, "training_examples": len(training), "evaluation_examples": len(evaluation),
            "training_intervals": len({(t.low, t.high) for t in training}),
            "evaluation_intervals": len({(t.low, t.high) for t in evaluation}),
            "production_promotion_eligible": False, "dataset_sha256": fixture_hash,
            "generator_sha256": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
            "seed": SEED, "sampler_seed": SEED + 1, "steps": steps, "learning_rate": learning_rate,
            "batch_size": batch_size, "parameters": sum(p.numel() for p in model.parameters()),
            "config": asdict(config), "torch": str(torch.__version__), "device": "cpu",
        }
        checkpoint = output / "coding-specialist.pt"
        save_checkpoint(checkpoint, model, tokenizer, training_state={"coding_specialist": provenance})
        restored, codec = load_checkpoint(checkpoint, "cpu")
        after = evaluate(restored, codec, evaluation)
    predictions_hash = _write(output / "predictions.json", {"before": before, "after": after})
    report = {
        **provenance, "optimizer_seconds": round(elapsed, 3),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "predictions_sha256": predictions_hash,
        "before": summarize(evaluation, before), "after": summarize(evaluation, after),
    }
    if control is not None:
        report["before_adaptation"] = summarize(evaluation, control)
    _write(output / "report.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--steps", type=int, default=1800)
    cli.add_argument("--adapt-steps", type=int, default=0, help="Continue with varied language positions.")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = train(args.out, args.steps, adapt_steps=args.adapt_steps)
    print(json.dumps({"before": result["before"], "after": result["after"]}, indent=2))
