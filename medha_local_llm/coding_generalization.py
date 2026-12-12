"""Train the native decoder on original Python problems with held-out combinations."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm.coding_pilot import (
    BINARY, OPERATIONS, PARAPHRASE, TRAINING_PROMPTS, prefix, return_expression, supervised_batch, tasks,
)
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer

PROMPTS = (
    "Write a Python function solve(x). {rule}",
    "In Python, implement solve(x). It must follow this rule. {rule}",
    "Use one return statement in a Python function named solve(x). {rule}",
    "Give only the Python definition of solve(x). {rule}",
)
SUFFIX_PROMPTS = (
    "{rule} Return just the Python definition of solve(x).",
    "{rule} Define solve(x) in Python with one return statement.",
)
RULES = {
    "affine": (
        "Multiply x by {a}, then add {b}.",
        "Start with x, scale it by a factor of {a}, and increase that result by {b}.",
        "Convert the raw input reading at {a} output units per input unit. Add the fixed offset {b} after converting.",
        "The input represents a raw reading. Each input unit counts for {a} output units. "
        "After applying that conversion, include a fixed offset of {b} in the returned value.",
        "x * {a} + {b}",
    ),
    "clamp": (
        "Clamp x to the inclusive limits {a} and {b}.",
        "Return x confined to the interval from {a} through {b}, including the endpoints.",
        "The permitted range runs from the lower limit {a} through the upper limit {b}. Clip readings outside it.",
        "Keep the reading unchanged inside the permitted range. Use the lower limit of {a} "
        "for readings below range and the upper limit of {b} for readings above range.",
        "max({a}, min(x, {b}))",
    ),
    "floor_shift": (
        "Add {a} to x, then floor-divide the result by {b}.",
        "Increase x by {a} and divide the adjusted value by {b}, rounding toward negative infinity.",
        "Calculate a whole-number index with offset {a} and divisor {b}. Apply floor rounding to the adjusted quotient.",
        "A whole-number index must use floor rounding, including below zero. First apply "
        "an offset of {a} to the input. Then return the floor of the quotient with divisor {b}.",
        "(x + {a}) // {b}",
    ),
}
OPERATORS = {**BINARY, ast.FloorDiv: operator.floordiv}
BOUNDS = {"min": min, "max": max}
PROBES = tuple(range(-24, 25)) + (-101, 101)
INTEGER = re.compile(r"(?<![\w.-])-?\d+(?!\w|\.\d)")
SLOTS = ("input_value_a", "input_value_b")
NARRATIVE_TRAINING = {
    "affine": "A raw reading needs calibration. The multiplier is {a} units per input unit, "
              "and the fixed offset is {b}. Scale first, then apply the offset to the converted reading.",
    "clamp": "The data logger allows readings between {a} and {b}, inclusive. "
             "A reading within those limits stays the same. A reading outside them takes the closer boundary value.",
    "floor_shift": "An index calculator shifts the input by the offset {a} before using divisor {b}. "
                   "Return the quotient rounded down, including for negative results.",
}
CHALLENGE = {
    "affine": "The input x is a measurement. To convert it, multiply by {a} and then add a bias of {b}. "
              "Supply solve(x) as plain Python.",
    "clamp": "Our logging rule accepts values from {a} to {b}. If an input falls outside that interval, "
             "return the nearest permitted endpoint. Implement this as solve(x).",
    "floor_shift": "Add {a} before dividing by {b}. When the quotient has a fractional part, choose the next "
                   "integer below it. Keep exact integer quotients. Show only the Python function solve(x).",
}


@dataclass(frozen=True)
class Example:
    family: str
    arguments: tuple[int, ...]
    prompt: str
    answer: str
    wording: str


def corpus(mixed_wording: bool = False) -> dict[str, list[Example]]:
    splits: dict[str, list[Example]] = {"train": [], "validation": [], "test": []}
    for family_index, (family, (brief, alternate, detailed, long, expression)) in enumerate(RULES.items()):
        for a in range(1, 9):
            for b in range(2, 10):
                # Pairs stay together across all wording variants.
                bucket = (a * 3 + b * 7 + family_index) % 10
                split = "train" if bucket < 7 else "validation" if bucket == 7 else "test"
                low = -a if family == "clamp" else a
                fields = {"a": low, "b": b}
                answer = "def solve(x):\n    return " + expression.format(**fields) + "\n"
                if split == "train":
                    templates = PROMPTS + SUFFIX_PROMPTS if mixed_wording else PROMPTS
                    rules = (brief, alternate, detailed)
                    if mixed_wording:
                        rules += (NARRATIVE_TRAINING[family],)
                    variants = [(template.format(rule=rule.format(**fields)), "training")
                                for template in templates for rule in rules]
                else:
                    variants = [
                        (f"Implement solve(x) in Python. {brief.format(**fields)}", "brief"),
                        (f"{long.format(**fields)} Provide the Python function solve(x).", "unseen_long"),
                    ]
                    if mixed_wording and split == "test":
                        variants.append((CHALLENGE[family].format(**fields), "new_challenge"))
                splits[split].extend(Example(family, (low, b), prompt, answer, wording) for prompt, wording in variants)

    previous_train, previous_test = tasks()
    for task in previous_train:
        splits["train"].extend(
            Example(task.operation, (task.value,), template.format(operation=task.operation, value=task.value),
                    task.answer, "training")
            for template in TRAINING_PROMPTS
        )
    for task in previous_test:
        splits["test"].append(Example(task.operation, (task.value,), task.prompt, task.answer, "prior_brief"))
        prompt = PARAPHRASE.format(operation=task.operation, value=task.value)
        splits["test"].append(Example(task.operation, (task.value,), prompt, task.answer, "prior_paraphrase"))
    return splits


# Vary the distance from each number to the answer. Boilerplate alone
# must not identify the operation or the position of a literal.
EXTENDED_RULES = {
    "affine": (
        "Multiply the incoming reading x by {a}. Once the reading is scaled, add {b} to the product.",
        "Scale x by {a} for the sensor. To finish the calibration, add a constant correction of {b}.",
    ),
    "clamp": (
        "Clip the input at {a} on the low side and at {b} on the high side. Keep other inputs unchanged.",
        "Use a minimum of {a} for the reading. Set the maximum to {b}. Clamp x within those limits.",
    ),
    "floor_shift": (
        "Add {a} to the incoming reading. Divide the sum by {b} and round down to the nearest integer.",
        "Add the shift {a} to x. With that adjustment complete, use floor division by {b} to get the index.",
    ),
}
EXTENDED_PROMPTS = (
    "{rule} Output only Python code for solve(x). Do not include tests, comments or a description.",
    "For the next stage of a data processing script, implement solve(x) in Python. {rule} Use integer arithmetic.",
    "{rule} I need this in a Python function named solve(x) for a series of recorded measurements.",
    "Write solve(x) for integer readings. {rule} Give just the function.",
)
SIMPLE_PROMPTS = (
    "Using x as input, {operation} {value}. Define solve(x) in Python.",
    "Please {operation} {value} in the body of Python function solve(x).",
    "The only operation on x is to {operation} {value}. Return solve(x) in Python.",
)
FAMILIES = (*RULES, *OPERATIONS)


def balanced_corpus() -> dict[str, list[Example]]:
    """Reserve validation values for simple operations too. Keep the original test bank fixed."""
    splits = corpus(mixed_wording=True)
    train = [row for row in splits["train"] if row.family in RULES]
    validation = []
    # Expand each distinct parameter pair exactly once, in stable order.
    pairs = {(row.family, row.arguments): row for row in train}
    for (family, (a, b)), row in pairs.items():
        brief, alternate, detailed, _, _ = RULES[family]
        variants = [(brief, EXTENDED_PROMPTS)]
        variants += [(rule, (*PROMPTS, *SUFFIX_PROMPTS, *EXTENDED_PROMPTS)) for rule in EXTENDED_RULES[family]]
        variants += [(rule, EXTENDED_PROMPTS) for rule in (alternate, detailed, NARRATIVE_TRAINING[family])]
        for rule, templates in variants:
            for template in templates:
                train.append(replace(row, prompt=template.format(rule=rule.format(a=a, b=b))))

    held = {"add": 3, "subtract": 5, "multiply by": 7}
    for task in tasks()[0]:
        if task.value == held[task.operation]:
            validation.append(Example(task.operation, (task.value,),
                                      f"Make solve(x) {task.operation} {task.value}. Write Python code only.",
                                      task.answer, "validation"))
        else:
            for template in (*TRAINING_PROMPTS, *SIMPLE_PROMPTS):
                train.append(Example(task.operation, (task.value,),
                                     template.format(operation=task.operation, value=task.value),
                                     task.answer, "training"))
    for row in splits["validation"]:
        if row.wording == "brief":
            # Validation and test have separate request templates.
            for template, rule in (
                ("Write solve(x) in Python. {rule}", RULES[row.family][1]),
                ("{rule} The code must be a standalone Python function solve(x) taking a single input.",
                 EXTENDED_RULES[row.family][0]),
            ):
                sentence = rule.format(a=row.arguments[0], b=row.arguments[1])
                validation.append(replace(row, wording="validation", prompt=template.format(rule=sentence)))
    return {"train": train, "validation": validation, "test": splits["test"]}


def family_groups(rows: list[Example]) -> list[torch.Tensor]:
    """Row indices for sampling and for macro-averaging held-out loss."""
    groups = [torch.tensor([i for i, row in enumerate(rows) if row.family == family]) for family in FAMILIES]
    if any(not len(group) for group in groups):
        raise ValueError("Balanced training and validation require every task family.")
    return groups


def transfer_panel(test: list[Example]) -> list[Example]:
    """Separate diagnostic for novel wording and out-of-range two-digit constants."""
    instructions = {
        "affine": "Apply gain {a} to x and then add {b} to the scaled signal.",
        "clamp": "Saturate x at the lower threshold {a} and the upper threshold {b}.",
        "floor_shift": "Shift x up by {a}, then divide by {b} and take the floor.",
        "add": "Add {a} to x.",
        "subtract": "Subtract {a} from x.",
        "multiply by": "Multiply x by {a}.",
    }
    cases = []
    for row in test:
        if row.wording not in {"brief", "prior_brief"}:
            continue
        values = dict(zip(("a", "b"), row.arguments))
        rule = instructions[row.family].format(**values)
        cases.append(replace(row, prompt=f"Code solve(x) in Python for my instrument. {rule}", wording="instrument"))
    for family in FAMILIES:
        for a, b in ((12, 35), (24, 11), (37, 42)):
            if family in RULES:
                low = -a if family == "clamp" else a
                args = (low, b)
                rule = RULES[family][0].format(a=low, b=b)
                expression = RULES[family][-1].format(a=low, b=b)
            else:
                args = (a,)
                rule = f"Please {family} {a}."
                expression = f"x {OPERATIONS[family][0]} {a}"
            cases.append(Example(family, args, PROMPTS[0].format(rule=rule),
                                 f"def solve(x):\n    return {expression}\n", "two_digit"))
    return cases


def _value(node: ast.expr, x: int) -> int:
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 100:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, x)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_value(node.left, x), _value(node.right, x))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BOUNDS
            and len(node.args) == 2 and not node.keywords):
        return BOUNDS[node.func.id](*(_value(arg, x) for arg in node.args))
    raise ValueError("Unsupported expression.")


def _targets(example: Example) -> tuple[int, ...]:
    a, *rest = example.arguments
    if not rest:
        return tuple(OPERATIONS[example.family][1](x, a) for x in PROBES)
    b = rest[0]
    if example.family == "affine":
        return tuple(sum([x] * a) + b for x in PROBES)
    if example.family == "clamp":
        return tuple(a if x < a else b if x > b else x for x in PROBES)
    return tuple(divmod(x + a, b)[0] for x in PROBES)


def passes(example: Example, code: str) -> bool:
    if len(code) > 360:
        return False
    try:
        expression = return_expression(code)
        return tuple(_value(expression, x) for x in PROBES) == _targets(example)
    except (SyntaxError, ValueError, ArithmeticError, RecursionError):
        return False


def abstract_prompt(prompt: str) -> tuple[str, dict[str, int]]:
    """Replace one or two explicit integer literals in read order."""
    values = [int(match.group()) for match in INTEGER.finditer(prompt)]
    if not 1 <= len(values) <= len(SLOTS) or any(abs(value) > 100 for value in values):
        raise ValueError("Expected one or two bounded integer literals.")
    bindings = dict(zip(SLOTS, values))
    slots = iter(bindings)
    return INTEGER.sub(lambda _: next(slots), prompt), bindings


def abstract_example(example: Example) -> Example:
    prompt, bindings = abstract_prompt(example.prompt)
    if tuple(bindings.values()) != example.arguments:
        raise ValueError("Prompt literal order disagrees with the reference.")
    if len(bindings) == 1:
        expression = f"x {OPERATIONS[example.family][0]} {SLOTS[0]}"
    else:
        expression = RULES[example.family][-1].format(a=SLOTS[0], b=SLOTS[1])
    return replace(example, prompt=prompt, answer=f"def solve(x):\n    return {expression}\n")


class _BindSlots(ast.NodeTransformer):
    def __init__(self, bindings: dict[str, int]) -> None:
        self.bindings = bindings

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.bindings:
            return ast.copy_location(ast.Constant(self.bindings[node.id]), node)
        return node


def bind_code(code: str, bindings: dict[str, int]) -> str:
    if len(code) > 360:
        return ""
    try:
        expression = _BindSlots(bindings).visit(return_expression(code))
        return f"def solve(x):\n    return {ast.unparse(ast.fix_missing_locations(expression))}\n"
    except (SyntaxError, ValueError, RecursionError):
        return ""


@torch.inference_mode()
def evaluate(model: MedhaTransformer, tokenizer: ByteBPETokenizer, examples: list[Example],
             number_binding: bool = False) -> dict:
    model.eval()
    cases = []
    for example in examples:
        text, bindings = abstract_prompt(example.prompt) if number_binding else (example.prompt, {})
        prompt = prefix(tokenizer, replace(example, prompt=text))
        fits = len(prompt) < model.config.block_size
        answer = ""
        if fits:
            output = model.generate(torch.tensor([prompt]), 40, top_k=1, top_p=1.0, temperature=1.0,
                                    eos_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(output[0, len(prompt):].tolist(), skip_special_tokens=True)
        bound = bind_code(answer, bindings) if number_binding else answer
        cases.append({"family": example.family, "arguments": example.arguments, "wording": example.wording,
                      "prompt": example.prompt, "model_output": answer, "output": bound,
                      "passed": passes(example, bound), "prompt_fits": fits})
    family_scores: dict[str, dict[str, int]] = {}
    wording_scores: dict[str, dict[str, int]] = {}
    for case in cases:
        for key, scores in (("family", family_scores), ("wording", wording_scores)):
            score = scores.setdefault(case[key], {"passed": 0, "total": 0})
            score["total"] += 1
            score["passed"] += int(case["passed"])
    return {"passed": sum(case["passed"] for case in cases), "total": len(cases),
            "by_family": family_scores, "by_wording": wording_scores, "cases": cases}


def train(output: Path, steps: int, threads: int, baseline_path: Path | None = None,
          number_binding: bool = False, mixed_wording: bool = False, balanced: bool = False) -> dict:
    if not 1 <= steps <= 5000 or not 1 <= threads <= 4:
        raise ValueError("Use 1–5,000 steps and 1–4 CPU threads.")
    if balanced and number_binding:
        raise ValueError("Balanced training generates raw numbers without an adapter.")
    mixed_wording = mixed_wording or balanced
    splits = balanced_corpus() if balanced else corpus(mixed_wording)
    split_keys = [{(row.family, row.arguments) for row in split} for split in splits.values()]
    if len(set.union(*split_keys)) != sum(map(len, split_keys)):
        raise ValueError("A task instance occurs in multiple splits.")
    if not all(passes(row, row.answer) for split in splits.values() for row in split):
        raise ValueError("A reference solution failed the independent checker.")
    # The additional panel rephrases test cases and adds larger values. It
    # contributes neither gradients nor checkpoint selection signals.
    transfer = transfer_panel(splits["test"]) if mixed_wording else []
    development_keys = split_keys[0] | split_keys[1]
    if any((row.family, row.arguments) in development_keys
           or not passes(row, row.answer) for row in transfer):
        raise ValueError("An extra diagnostic overlaps training or validation, or fails its checker.")
    output.mkdir(parents=True, exist_ok=False)
    encoded = (json.dumps({key: [asdict(row) for row in rows] for key, rows in splits.items()})
               + "\n").encode("utf-8")
    (output / "fixtures.json").write_bytes(encoded)
    transfer_bytes = (json.dumps([asdict(row) for row in transfer]) + "\n").encode("utf-8")
    if transfer:
        (output / "transfer.json").write_bytes(transfer_bytes)
    torch.set_num_threads(threads)
    torch.manual_seed(128)
    train_rows = [abstract_example(row) for row in splits["train"]] if number_binding else splits["train"]
    val_rows = [abstract_example(row) for row in splits["validation"]] if number_binding else splits["validation"]
    # Keep digits as individual byte tokens regardless of surrounding whitespace
    # or punctuation. The decoder must learn to emit the actual numbers itself.
    texts = [text for row in train_rows for text in (row.prompt, row.answer)]
    tokenizer = ByteBPETokenizer.train([re.sub(r"\d", " ", text) for text in texts] if balanced else texts,
                                       vocab_size=512)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=256, n_embed=96, n_heads=4,
                         n_kv_heads=2, n_layers=3, dropout=0.0)
    model = MedhaTransformer(config)
    # Evaluation and loading optional baselines consume RNG state. Keep them
    # independent of optimization so changing the test set cannot change weights.
    with torch.random.fork_rng(devices=[]):
        initial = evaluate(model, tokenizer, splits["test"], number_binding)
    baseline = None
    if baseline_path:
        with torch.random.fork_rng(devices=[]):
            previous, previous_tokenizer = load_checkpoint(baseline_path, "cpu")
            baseline = evaluate(previous, previous_tokenizer, splits["test"])
        with baseline_path.open("rb") as stream:
            baseline["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        baseline["parameters"] = sum(p.numel() for p in previous.parameters())

    inputs, labels = supervised_batch(tokenizer, train_rows)
    val_inputs, val_labels = supervised_batch(tokenizer, val_rows)
    if max(inputs.size(1), val_inputs.size(1)) > config.block_size:
        raise ValueError("An encoded training or validation example exceeds the context window.")
    if balanced:
        train_groups, val_groups = family_groups(train_rows), family_groups(val_rows)
        weights = torch.ones(tokenizer.vocab_size)
        weights[ord("0"):ord("9") + 1] = 4.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0002)
    checkpoint = output / "medha-coding-generalization.pt"
    seen_prompts = {row.prompt for row in train_rows}
    validation_prompts = {row.prompt for row in val_rows}
    test_prompts = [abstract_prompt(row.prompt)[0] if number_binding else row.prompt for row in splits["test"]]
    metadata = {
        "origin": "original synthetic Python exercises",
        "dataset_sha256": hashlib.sha256(encoded).hexdigest(),
        "transfer_sha256": hashlib.sha256(transfer_bytes).hexdigest() if transfer else None,
        "test_prompts_seen_in_training": sum(prompt in seen_prompts for prompt in test_prompts),
        "unique_test_prompts": len(set(test_prompts)),
        "test_prompts_seen_in_validation": sum(prompt in validation_prompts for prompt in test_prompts),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": 128, "steps": steps, "batch_size": 12, "threads": threads, "torch_version": str(torch.__version__),
        "parameters": sum(p.numel() for p in model.parameters()),
        "split_sizes": {key: len(rows) for key, rows in splits.items()},
        "number_binding": number_binding,
        "mixed_wording": mixed_wording,
        "balanced": balanced,
        "selection": "macro_family_loss" if balanced else "token_loss",
        "production_promotion_eligible": False,
    }
    history = []
    best_loss = float("inf")
    best_step = 0
    started = time.monotonic()
    for step in range(steps + 1):
        if step:
            model.train()
            if balanced:
                batch = torch.cat([indices[torch.randint(len(indices), (2,))] for indices in train_groups])
            else:
                batch = torch.randint(len(train_rows), (metadata["batch_size"],))
            optimizer.zero_grad(set_to_none=True)
            targets = labels[batch]
            width = int(torch.where(targets != -100)[1].max()) + 1
            logits, _ = model(inputs[batch, :width])
            loss = F.cross_entropy(logits.flatten(0, 1), targets[:, :width].flatten(),
                                   weight=weights if balanced else None, ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss is not finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        if step == 0 or step % 200 == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                logits, _ = model(val_inputs)

                def validation_loss(indices: torch.Tensor) -> float:
                    return F.cross_entropy(logits[indices].flatten(0, 1), val_labels[indices].flatten(),
                                           ignore_index=-100).item()

                validation_by_family = ({name: validation_loss(indices) for name, indices in zip(FAMILIES, val_groups)}
                                        if balanced else {})
                held_loss = (sum(validation_by_family.values()) / len(validation_by_family) if balanced else
                             validation_loss(torch.arange(len(val_rows))))
            row = {"step": step, "validation_loss": held_loss, "by_family": validation_by_family,
                   "elapsed_seconds": round(time.monotonic() - started, 2)}
            print(json.dumps(row), flush=True)
            history.append(row)
            if 0 < step and held_loss < best_loss:
                best_loss, best_step = held_loss, step
                save_checkpoint(checkpoint, model, tokenizer,
                                training_state={"coding_generalization": {**metadata, "best_step": best_step}})

    restored, restored_tokenizer = load_checkpoint(checkpoint, "cpu")
    with checkpoint.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {**metadata, "best_step": best_step, "checkpoint_sha256": checkpoint_sha,
              "validation": history, "untrained": initial, "prior_checkpoint": baseline,
              "trained": evaluate(restored, restored_tokenizer, splits["test"], number_binding)}
    if transfer:
        report["transfer"] = evaluate(restored, restored_tokenizer, transfer, number_binding)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--number-binding", action="store_true")
    parser.add_argument("--mixed-wording", action="store_true")
    parser.add_argument("--balanced", action="store_true", help="Balance all six families and train raw digit copying.")
    args = parser.parse_args()
    report = train(args.out, args.steps, args.threads, args.baseline_checkpoint,
                   args.number_binding, args.mixed_wording, args.balanced)
    for key in ("untrained", "prior_checkpoint", "trained", "transfer"):
        if score := report.get(key):
            print(json.dumps({"panel": key, "passed": score["passed"], "total": score["total"],
                              "by_wording": score["by_wording"]}))


if __name__ == "__main__":
    main()
