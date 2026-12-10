"""Measure a native checkpoint on six small, original coding diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from medha_local_llm.coding_pilot import Task, passes
from medha_local_llm.model import MedhaTransformer, load_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer


@dataclass(frozen=True)
class Exercise:
    id: str
    skill: str
    prompt: str
    check: Callable[[str], bool]


@dataclass(frozen=True)
class ToolExercise:
    id: str
    requested_file: str
    files: dict[str, str]


def code_check(operation: str, number: int) -> Callable[[str], bool]:
    task = Task(operation, number, "", "")
    return lambda response: passes(task, response.strip())


def integer_answer(response: str, expected: int) -> bool:
    return response.strip() == str(expected)


def is_counterexample(response: str, reference: Callable[[int], int], mutant: Callable[[int], int]) -> bool:
    value = response.strip()
    if value not in {str(n) for n in range(-10, 11)}:
        return False
    n = int(value)
    return reference(n) != mutant(n)


def repo_patch(response: str, expected_file: str, check: Callable[[str], bool]) -> bool:
    # The prompt exposes a tiny two-file fixture. Only score the requested file and replacement.
    path, separator, replacement = response.strip().partition("|")
    return bool(separator and path.strip() == expected_file and check(replacement))


def exercises() -> list[Exercise]:
    return [
        Exercise("generate-add-11", "code_generation", "Write a Python function solve(x) to add 11.", code_check("add", 11)),
        Exercise("generate-scale-12", "code_generation", "Write a Python function solve(x) to multiply by 12.",
                 code_check("multiply by", 12)),
        Exercise("explain-argument", "code_understanding", "def f(x): return x - 3\nWhat is f(10)? Integer only.",
                 lambda answer: integer_answer(answer, 7)),
        Exercise("explain-floor", "code_understanding", "def f(x): return x // 4\nWhat is f(11)? Integer only.",
                 lambda answer: integer_answer(answer, 2)),
        Exercise("debug-sign", "debugging", "Fix Python: def solve(x): return x - 5\nIt should add 5. Give the full function.",
                 code_check("add", 5)),
        Exercise("debug-scale", "debugging", "Fix Python: def solve(x): return x + 6\nIt should multiply by 6. Give the function.",
                 code_check("multiply by", 6)),
        Exercise("test-zero", "testing", "Test f(x)=x+2 against a bug only at x=0. Give only a counterexample integer.",
                 lambda answer: is_counterexample(answer, lambda x: x + 2, lambda x: x + 2 if x else 9)),
        Exercise("test-negative", "testing", "Correct f(x)=abs(x); buggy f(x)=x. Give only one integer from -10 to 10 exposing the bug.",
                 lambda answer: is_counterexample(answer, abs, lambda x: x)),
        Exercise("repo-fee", "repository_engineering",
                 "main.py imports solve from fee.py. fee.py has def solve(x): return x+2. Make it add 4. Reply file|full function.",
                 lambda answer: repo_patch(answer, "fee.py", code_check("add", 4))),
        Exercise("repo-pages", "repository_engineering",
                 "ui.py imports solve from pages.py. pages.py has def solve(x): return x+2. Make it subtract 2. Reply file|full function.",
                 lambda answer: repo_patch(answer, "pages.py", code_check("subtract", 2))),
    ]


def complete(model: MedhaTransformer, tokenizer: ByteBPETokenizer, prompt: str) -> tuple[str, str | None]:
    tokens = tokenizer.encode_chat([{"role": "user", "content": prompt}], add_assistant_prompt=True)
    if len(tokens) >= model.config.block_size:
        return "", "context_exceeded"
    generated = model.generate(torch.tensor([tokens]), max_new_tokens=40, top_k=1, top_p=1.0, temperature=1.0,
                               eos_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(generated[0, len(tokens):].tolist(), skip_special_tokens=True)
    return answer, None


def tool_case(exercise: ToolExercise, answer: Callable[[str], tuple[str, str | None]]) -> dict:
    listing = ", ".join(exercise.files)
    first, failure = answer(f"Files: {listing}. To read {exercise.requested_file}, reply only READ {exercise.requested_file}.")
    calls = []
    second = ""
    if not failure and first.strip() == f"READ {exercise.requested_file}":
        # The tool can only read a named entry from an in-memory fixture.
        value = exercise.files[exercise.requested_file]
        calls.append({"tool": "read_fixture", "name": exercise.requested_file, "observation": value})
        second, failure = answer(f"You read {exercise.requested_file} and observed {value}. Reply only with the integer.")
        passed = failure is None and second.strip() == value
    else:
        passed = False
        failure = failure or "valid_tool_call_missing"
    return {"id": exercise.id, "skill": "agentic_coding", "request_output": first, "tool_calls": calls,
            "answer": second, "passed": passed, "failure": None if passed else failure or "incorrect_completion"}


def run(checkpoint: Path) -> dict:
    torch.set_num_threads(1)
    model, tokenizer = load_checkpoint(checkpoint, "cpu")
    model.eval()

    def answer(prompt: str) -> tuple[str, str | None]:
        return complete(model, tokenizer, prompt)

    results = []
    for exercise in exercises():
        output, failure = answer(exercise.prompt)
        passed = not failure and exercise.check(output)
        results.append({"id": exercise.id, "skill": exercise.skill, "prompt": exercise.prompt,
                        "output": output, "passed": passed, "failure": None if passed else failure or "incorrect_answer"})
    for fixture in [
        ToolExercise("agent-stock", "stock.txt", {"stock.txt": "13", "old.txt": "9"}),
        ToolExercise("agent-total", "total.txt", {"note.txt": "8", "total.txt": "21"}),
    ]:
        results.append(tool_case(fixture, answer))
    skills = sorted({result["skill"] for result in results})
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "scope": "small Python diagnostics, two cases per skill; not a sealed benchmark",
        "checkpoint_sha256": checkpoint_sha256,
        "training_during_evaluation": False,
        "skills": {skill: {"passed": sum(row["passed"] for row in results if row["skill"] == skill),
                           "total": sum(row["skill"] == skill for row in results),
                           "context_exceeded": sum(row["skill"] == skill and row["failure"] == "context_exceeded"
                                                   for row in results)} for skill in skills},
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.checkpoint)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["skills"], indent=2))


if __name__ == "__main__":
    main()
