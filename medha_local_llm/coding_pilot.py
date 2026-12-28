"""Run a small native coding SFT experiment on original, offline fixtures."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import re
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol, Sequence

import torch
from torch import nn

from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer

CATALOGUE = "data-pools/coding/SOURCES.json"
OPERATIONS = {
    "add": ("+", operator.add),
    "subtract": ("-", operator.sub),
    "multiply by": ("*", operator.mul),
}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
PROBES = (-7, -1, 0, 3, 19)
VERSION = "1"
TRAINING_PROMPTS = (
    "Write a Python function solve(x) to {operation} {value}.",
    "Write a function named solve(x) in Python. It should {operation} {value}.",
    "In Python, have solve(x) {operation} {value}.",
    "Implement solve(x) to {operation} {value}. Use Python.",
    "Return a Python function called solve(x) that will {operation} {value}.",
    "Use Python. Define solve(x) so it can {operation} {value}.",
)
PARAPHRASE = "In Python, {operation} {value} with a function named solve(x)."
NEW_PHRASING = "For Python, define solve(x) and {operation} {value}."


@dataclass(frozen=True)
class Task:
    operation: str
    value: int
    prompt: str
    answer: str


def audit_catalogue(commit: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Provide the full commit SHA of the coding catalogue.")
    root = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output(["git", "show", f"{commit}:{CATALOGUE}"], cwd=root)
    catalogue = json.loads(raw)
    if catalogue.get("pool_id") != "medha-coding":
        raise ValueError("Expected Nivaru's coding pool registry.")
    return {
        "commit": commit,
        "path": CATALOGUE,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "listed_sources": len(catalogue["sources"]),
        "rights_statuses": {row["id"]: row["rights_status"] for row in catalogue["sources"]},
        # The registry points to sources. It cannot attest that an acquired shard is approved.
        "catalogue_rows_used_for_training": 0,
    }


def tasks() -> tuple[list[Task], list[Task]]:
    train, held_out = [], []
    for index, (action, (symbol, _)) in enumerate(OPERATIONS.items()):
        for value in range(1, 10):
            answer = f"def solve(x):\n    return x {symbol} {value}\n"
            task = Task(action, value, f"Write a Python function solve(x) to {action} {value}.", answer)
            (held_out if (index + value) % 4 == 0 else train).append(task)
    return train, held_out


def evaluate_expression(node: ast.expr, x: int) -> int:
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 100:
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](evaluate_expression(node.left, x), evaluate_expression(node.right, x))
    raise ValueError("Unsupported expression")


def program_values(code: str) -> tuple[int, ...] | None:
    """Interpret an allowlisted solve(x) expression on fixed probe inputs."""
    # Generated answers are inspected as a restricted AST and are never executed.
    if len(code) > 240:
        return None
    try:
        module = ast.parse(code)
        if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
            return None
        function = module.body[0]
        args = function.args
        if (function.name != "solve" or getattr(function, "type_params", ()) or function.decorator_list
                or function.returns is not None or args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
                or len(args.args) != 1 or args.args[0].arg != "x" or args.args[0].annotation is not None
                or len(function.body) != 1 or not isinstance(function.body[0], ast.Return)
                or function.body[0].value is None):
            return None
        return tuple(evaluate_expression(function.body[0].value, x) for x in PROBES)
    except (SyntaxError, ValueError, RecursionError):
        return None


def passes(task: Task, code: str) -> bool:
    expected = OPERATIONS[task.operation][1]
    return program_values(code) == tuple(expected(x, task.value) for x in PROBES)


class SupervisedPair(Protocol):
    """Both coding experiments mask the prompt and learn only assistant targets."""

    @property
    def prompt(self) -> str: ...

    @property
    def answer(self) -> str: ...


def prefix(tokenizer: ByteBPETokenizer, task: SupervisedPair) -> list[int]:
    return tokenizer.encode_chat([{"role": "user", "content": task.prompt}], add_assistant_prompt=True)


def supervised_batch(tokenizer: ByteBPETokenizer, examples: Sequence[SupervisedPair]) -> tuple[torch.Tensor, torch.Tensor]:
    records = []
    for task in examples:
        context = prefix(tokenizer, task)
        completion = tokenizer.encode(task.answer) + [tokenizer.eos_token_id]
        records.append((context + completion[:-1], [-100] * (len(context) - 1) + completion))
    width = max(len(inputs) for inputs, _ in records)
    inputs = torch.tensor([x + [tokenizer.eos_token_id] * (width - len(x)) for x, _ in records])
    targets = torch.tensor([y + [-100] * (width - len(y)) for _, y in records])
    return inputs, targets


@torch.inference_mode()
def evaluate(model: MedhaTransformer, tokenizer: ByteBPETokenizer, examples: list[Task]) -> dict:
    model.eval()
    cases = []
    for task in examples:
        prompt = prefix(tokenizer, task)
        context = torch.tensor([prompt])
        generated = model.generate(context, 36, temperature=1.0, top_k=1, top_p=1.0,
                                   eos_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(generated[0, len(prompt):].tolist(), skip_special_tokens=True)
        cases.append({"prompt": task.prompt, "operation": task.operation, "value": task.value,
                      "output": text, "passed": passes(task, text)})
    return {"passed": sum(case["passed"] for case in cases), "total": len(cases), "cases": cases}


def run_pilot(output: Path, catalogue: dict, steps: int, diverse_prompts: bool = False) -> dict:
    if not 1 <= steps <= 5_000:
        raise ValueError("Pilot supports 1 to 5,000 optimizer steps.")
    train, held_out = tasks()
    if not {(task.operation, task.value) for task in train}.isdisjoint(
        (task.operation, task.value) for task in held_out
    ):
        raise ValueError("Training and evaluation task instances overlap.")
    def rewrite(task: Task, template: str) -> Task:
        return replace(task, prompt=template.format(operation=task.operation, value=task.value))

    paraphrased = [rewrite(task, PARAPHRASE) for task in held_out]
    new_phrasing = [rewrite(task, NEW_PHRASING) for task in held_out]
    train = ([rewrite(task, template) for task in train for template in TRAINING_PROMPTS]
             if diverse_prompts else train)
    if not all(passes(task, task.answer) for task in train + held_out):
        raise ValueError("Reference answers fail the independent evaluator.")
    fixture = {"train": train, "evaluation": held_out, "paraphrased_evaluation": paraphrased,
               "new_phrasing_evaluation": new_phrasing}
    encoded_fixture = (json.dumps({split: [asdict(t) for t in rows] for split, rows in fixture.items()},
                                  indent=2) + "\n").encode("utf-8")
    output.mkdir(parents=True, exist_ok=False)
    (output / "original-fixtures.json").write_bytes(encoded_fixture)
    torch.set_num_threads(1)
    torch.manual_seed(128)
    tokenizer = ByteBPETokenizer.train([text for task in train for text in (task.prompt, task.answer)], vocab_size=320, version=1)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=96, n_embed=48, n_heads=4,
                         n_kv_heads=2, n_layers=2, dropout=0.0)
    model = MedhaTransformer(config)
    baseline = evaluate(model, tokenizer, held_out)
    baseline_paraphrased = evaluate(model, tokenizer, paraphrased)
    baseline_new_phrasing = evaluate(model, tokenizer, new_phrasing)
    inputs, targets = supervised_batch(tokenizer, train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.train()
    for _ in range(steps):
        indices = torch.randint(len(train), (8,))
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(inputs[indices])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets[indices].flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    checkpoint = output / "coding-pilot.pt"
    provenance = {
        "scope": "original local pilot, single Python code-generation task family",
        "pipeline_version": VERSION,
        "production_promotion_eligible": False,
        "catalogue": catalogue,
        "dataset_sha256": hashlib.sha256(encoded_fixture).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": asdict(config), "steps": steps, "seed": 128, "learning_rate": 0.002, "torch_version": str(torch.__version__),
        "training_examples": len(train), "diverse_prompts": diverse_prompts, "functional_probes": PROBES,
    }
    save_checkpoint(checkpoint, model, tokenizer, training_state={"coding_pilot": provenance})
    restored, restored_tokenizer = load_checkpoint(checkpoint, "cpu")
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {**provenance, "checkpoint_sha256": checkpoint_sha256,
              "baseline": baseline, "trained": evaluate(restored, restored_tokenizer, held_out),
              "baseline_paraphrased": baseline_paraphrased,
              "trained_paraphrased": evaluate(restored, restored_tokenizer, paraphrased),
              "baseline_new_phrasing": baseline_new_phrasing,
              "trained_new_phrasing": evaluate(restored, restored_tokenizer, new_phrasing)}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue-commit", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--diverse-prompts", action="store_true")
    args = parser.parse_args()
    report = run_pilot(args.out, audit_catalogue(args.catalogue_commit), args.steps, args.diverse_prompts)
    print(json.dumps({name: {key: report[name][key] for key in ("passed", "total")}
                      for name in ("baseline", "trained", "baseline_paraphrased", "trained_paraphrased",
                                   "baseline_new_phrasing", "trained_new_phrasing")}, indent=2))


if __name__ == "__main__":
    main()
