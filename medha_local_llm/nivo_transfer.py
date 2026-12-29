"""Continue the Nivaru v3 pilot on authored Python and formula tasks, offline."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import torch

from medha_local_llm import coding_pilot, nivo_pilot, train
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import FORMULAS, dialogue, serialize
from medha_local_llm.train import Conversation

# No training wording is copied from the original pilot's evaluation prompts.
# The split on operation/constant is made in coding_pilot.tasks before expansion.
PYTHON_TRAIN = (
    "Please {op} {n} in Python using solve(x).",
    "In Python, {op} {n}. Name the function solve(x).",
    "I need to {op} {n} with solve(x). Write Python.",
    "Can you {op} {n} in a function called solve(x)?",
    "Python function needed. First take x, then {op} {n}. Name it solve(x).",
    "To {op} {n}, implement solve(x) in Python.",
    "In Python, {op} {n} using a function called solve(x).",
    "Python only. Define solve(x) and {op} {n}.",
    "Create solve(x) to {op} {n} in Python.",
    "Write Python code for solve(x). Return {expr}.",
    "Use a Python function named solve(x) to compute {words}.",
    "In Python, return {words} using solve(x).",
    "Implement {expr} as a Python function called solve(x).",
    "For a Python solution, {op} {n} and call the function solve(x).",
    "I want {words}. Show the Python function solve(x).",
    "Code solve(x) in Python for {expr}.",
)
PYTHON_TEST = (
    "Could you {op} {n} with solve(x) in Python?",
    "My Python function needs to {op} {n}. Call it solve(x).",
    "Provide solve(x) in Python so I can {op} {n}.",
    "I need a Python solve(x) that returns {words}.",
    "Write solve(x) in Python. Its result should be {expr}.",
    "In Python, how would you {op} {n} inside solve(x)? Return code only.",
)
AFFINE_TRAIN = (
    "In Python, define solve(x) to multiply by {a} and then {op} {b}.",
    "Write solve(x) in Python. Multiply x by {a}, then {op} {b}.",
    "Python function solve(x) should return x * {a} {symbol} {b}.",
    "In Python, multiply by {a} then {op} {b} using solve(x).",
    "Implement x * {a} {symbol} {b} as a Python function named solve(x).",
    "Define solve(x) in Python for x times {a} {word} {b}.",
)
AFFINE_TEST = (
    "Can you write Python solve(x) to multiply by {a}, then {op} {b}?",
    "Please implement solve(x) in Python to return x * {a} {symbol} {b}.",
    "I need x times {a} {word} {b}. Write the Python function solve(x).",
)
EQUATION_TRAIN = (
    "Given {values}, write the {quantity} formula with values substituted.",
    "For {values}, set up the {quantity} equation without solving.",
    "With {values}, show the substitution for {quantity}.",
    "Set up the formula for {quantity} using {values}. Keep the numbers.",
    "Show the {quantity} equation with numbers for {values}.",
    "What is the formula for {quantity} if {values}? Substitute only.",
    "Substitute for {quantity} using {left}, {right}. Leave the expression unevaluated.",
    "Find {quantity} from {values}. Write the expression only.",
)
EQUATION_TEST = (
    "Use {values} to write the equation for {quantity} with numbers.",
    "How do I set up {quantity} when {values}? Leave it unevaluated.",
    "For {values}, which expression gives {quantity}? Substitute only.",
)
# A separate challenge. The order of measurements is reversed, including
# for noncommutative pressure and speed. Never reverse the expected answer.
REVERSE_TRAIN = (
    "Given {right} and {left}, substitute into the formula for {quantity}.",
    "Show {quantity} substitution given {right}, then {left}.",
    "For {right} and {left}, set up the formula for {quantity}.",
)
REVERSE_TEST = ("I have {right} and {left}. Write the {quantity} equation with values substituted.",)
WORDS = {"add": "plus", "subtract": "minus", "multiply by": "times"}


# Extra wording for a separate short refinement. Only training values reach
# these templates. Keep the original prompts and all probes unchanged.
WORD_PROBLEMS = {
    "add": (
        "I have x books and receive {n} more. Give the new total as Python solve(x).",
        "Write solve(x) in Python. A score of x increases by {n} points.",
        "An instrument reads x, which is {n} below the true value. Correct it with Python solve(x).",
        "An account starts with x credits. Deposit {n}. Use solve(x) to return the new Python balance.",
        "Increase x by {n}. I want a Python function called solve(x).",
    ),
    "subtract": (
        "There are x books and I lend out {n}. Write Python solve(x) for the number left.",
        "Write solve(x) in Python. A score of x drops by {n} points.",
        "An instrument reads x, which is {n} above the true value. Correct it with Python solve(x).",
        "An account starts with x credits. Withdraw {n}. Return the balance as Python solve(x).",
        "Take {n} away from x. I want a Python function called solve(x).",
    ),
    "multiply by": (
        "There are x boxes of {n} apples each. Write Python solve(x) for the total.",
        "Write solve(x) in Python. A score of x is scaled by a factor of {n}.",
        "A factory makes {n} gears per hour. For x hours, return the count as Python solve(x).",
        "There are {n} credits for each of x events. Write a Python function solve(x) for the total.",
        "Scale x by {n}. I want a Python function called solve(x).",
    ),
}
TWO_STEP = (
    "A calibration has gain {a}. After scaling x, {op} {b}. Return Python solve(x).",
    "Use solve(x) in Python to multiply x by {a} and {op} {b}.",
    "Write Python solve(x) for the expression x * {a} {symbol} {b}.",
    "Calculate x times {a} {word} {b} in a Python function named solve(x).",
    "Start with x and multiply by {a}. Next, {op} {b}. Write Python solve(x).",
    "Python only. Return x * {a} {symbol} {b} from solve(x).",
)
SITUATIONS = {
    "force": (
        "An object has a mass of {x} kg and accelerates at {y} m/s². Set up net force.",
        "A {x} kg truck changes velocity at {y} m/s². Show the force calculation but do not evaluate.",
        "The acceleration is {y} m/s² for a {x} kg crate. Express the force using these numbers.",
        "A net force gives an acceleration of {y} m/s² to a {x} kg load. Write its formula.",
    ),
    "pressure": (
        "A force of {x} N is distributed across {y} m². Set up pressure.",
        "A piston supplies {x} N over {y} m². Write the pressure substitution in Pa.",
        "A surface of {y} m² feels a normal load of {x} N. Give the pressure as an expression.",
        "On {y} m² a block exerts {x} N. Show the pressure calculation but do not evaluate.",
    ),
    "speed": (
        "A runner covers {x} m in {y} s. Set up average speed.",
        "A train goes {x} m over {y} s. Write its speed as a ratio.",
        "Over {y} s a belt travels {x} m. Show the speed formula using these numbers.",
        "After {y} s the distance travelled is {x} m. Show the speed calculation but do not evaluate.",
    ),
    "voltage": (
        "A circuit draws {x} A through a resistance of {y} Ω. Set up voltage.",
        "Given {x} A through {y} Ω, substitute into Ohm's law for the voltage drop.",
        "The resistance is {y} Ω and current is {x} A. Show the voltage calculation but do not evaluate.",
        "Through {y} Ω I measure {x} A. Write the voltage formula using these numbers.",
    ),
}


def examples(*, refine: bool = False) -> tuple[list[Conversation], dict[str, list[Conversation]]]:
    """Retain the original training mix and add only non-reserved targets."""
    rows, development = nivo_pilot.fixtures()
    if refine:
        # Replay the three training variants for each starter question.
        starter = train.parse_conversations((train.ROOT / "data/training.txt").read_text(encoding="utf-8"))
        answers = {row[-1]["content"] for row in starter}
        rows.extend([row for row in rows if row[-1]["content"] in answers] * 5)
    tests = {key: [] for key in ("python", "affine", "equation", "reversed_equation")}

    def emit(group: str, held: bool, answer: str, patterns: tuple[str, ...], **values: str | int) -> None:
        destination = tests[group] if held else rows
        for template in patterns:
            destination.append(dialogue(template.format(**values), answer))

    train_tasks, reserved = coding_pilot.tasks()
    for held, tasks in ((False, train_tasks), (True, reserved)):
        for task in tasks:
            op, n = task.operation, task.value
            symbol = coding_pilot.OPERATIONS[op][0]
            emit("python", held, task.answer, PYTHON_TEST if held else PYTHON_TRAIN,
                 op=op, n=n, expr=f"x {symbol} {n}", words=f"x {WORDS[op]} {n}")
            if refine and not held:
                emit("python", False, task.answer, WORD_PROBLEMS[op], n=n)

    # Compose two individually trained operations. Exclude even the component
    # operations reserved for the one-step Python tests from these examples.
    for scale in train_tasks:
        if scale.operation != "multiply by" or scale.value == 1:
            continue
        for offset in train_tasks:
            if offset.operation == "multiply by":
                continue
            a, b, op = scale.value, offset.value, offset.operation
            symbol = coding_pilot.OPERATIONS[op][0]
            held = (a + 2 * b) % 5 == 0
            patterns = AFFINE_TRAIN + TWO_STEP if refine else AFFINE_TRAIN
            emit("affine", held, f"def solve(x):\n    return x * {a} {symbol} {b}\n",
                 AFFINE_TEST if held else patterns, a=a, b=b, op=op, symbol=symbol, word=WORDS[op])

    for x in range(1, 10):
        for y in range(1, 10):
            held = (x + 2 * y) % 5 == 0
            for quantity, name, u, other, v, symbol, op, unit in FORMULAS:
                left, right = f"{name} {x} {u}", f"{other} {y} {v}"
                answer = f"{symbol} = ({x} {op} {y}) {unit}"
                fields = dict(quantity=quantity, left=left, right=right, values=f"{left} and {right}")
                emit("equation", held, answer, EQUATION_TEST if held else EQUATION_TRAIN, **fields)
                emit("reversed_equation", held, answer, REVERSE_TEST if held else REVERSE_TRAIN, **fields)
                if refine and not held:
                    emit("equation", False, answer, SITUATIONS[quantity], x=x, y=y)

    # Prompt disjointness alone is insufficient when tasks have many wordings.
    targets = {row[-1]["content"] for row in rows}
    prompts = {json.dumps(row[:-1], sort_keys=True) for row in rows}
    for probes in (development, nivo_pilot.transfer_fixtures(), tests, scenarios()):
        for group, batch in probes.items():
            for row in batch:
                key = json.dumps(row[:-1], sort_keys=True)
                if key in prompts or (group.startswith(("python", "equation", "affine", "reversed_"))
                                      and row[-1]["content"] in targets):
                    raise ValueError("Training or evaluation split overlap.")
                prompts.add(key)
    return rows, tests


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scenarios() -> dict[str, list[Conversation]]:
    """Handwritten questions outside the template families. Keep fixed for replay."""
    coding = [
        ("A counter starts at x and goes up by 4. Give the new count in Python as solve(x).", "+", 4),
        ("A sensor reading x is low by a fixed offset of 8. Code the corrected value as solve(x) in Python.", "+", 8),
        ("I spent 3 out of x credits. Write the remaining balance as a Python function solve(x).", "-", 3),
        ("The first 7 bytes of an x-byte packet are a header. Implement solve(x) in Python for the payload size.", "-", 7),
        ("I need twice the input. Write solve(x) in Python for a scale factor of 2.", "*", 2),
        ("Each tray holds 6 parts. Return the total for x trays from a Python function called solve(x).", "*", 6),
    ]
    engineering = [
        ("A cart of mass 3 kg accelerates at 1 m/s². Show the net force formula with the values plugged in.", "F = (3 * 1) N"),
        ("What force gives a 6 kg sled an acceleration of 7 m/s²? Leave the product unevaluated.", "F = (6 * 7) N"),
        ("To accelerate at 3 m/s² with a mass of 4 kg, how would I set up the force expression?", "F = (4 * 3) N"),
        ("A thrust produces 9 m/s² on a 7 kg body. Write force in newtons as a product.", "F = (7 * 9) N"),
        ("A normal load of 8 N is spread over 6 m². Substitute into the pressure equation only.", "p = (8 / 6) Pa"),
        ("Show the pressure setup for 9 N acting uniformly over 8 m². Do not divide yet.", "p = (9 / 8) Pa"),
        ("An area of 2 m² carries 1 N of normal force. Show the pressure as a fraction.", "p = (1 / 2) Pa"),
        ("Over a 4 m² plate I apply a perpendicular force of 2 N. Set up the pressure formula in pascals.", "p = (2 / 4) Pa"),
        ("A rover travels 9 m in 8 s. Write its average speed with the given numbers, unsimplified.", "v = (9 / 8) m/s"),
        ("A belt moves 4 m during 3 s. How should I substitute into the speed formula?", "v = (4 / 3) m/s"),
        ("In 7 s a robot covers 6 m. Show the expression for average speed without calculating.", "v = (6 / 7) m/s"),
        ("It took 4 s to travel 2 m. Show the speed equation with these readings.", "v = (2 / 4) m/s"),
        ("A current of 7 A flows through 9 Ω. Give the voltage drop as an unevaluated expression.", "V = (7 * 9) V"),
        ("Substitute 1 A and 2 Ω into Ohm's law to get the voltage. Leave it as a product.", "V = (1 * 2) V"),
        ("My resistor is 6 Ω and carries 8 A. Show the voltage equation using these values.", "V = (8 * 6) V"),
        ("Across a 1 Ω resistor, 3 A flows. How should I set up the voltage calculation?", "V = (3 * 1) V"),
    ]
    return {"python": [dialogue(prompt, f"def solve(x):\n    return x {op} {n}\n") for prompt, op, n in coding],
            "equation": [dialogue(prompt, answer) for prompt, answer in engineering]}


def probe_sets() -> dict[str, dict[str, list[Conversation]]]:
    return {"development": nivo_pilot.fixtures()[1], "transfer": nivo_pilot.transfer_fixtures(),
            "additional": examples()[1], "scenarios": scenarios()}


def same_program(actual: str, expected: str) -> bool:
    """Reject extra statements and unsupported Python. Never execute generated code."""
    reference = coding_pilot.program_values(expected)
    return reference is not None and coding_pilot.program_values(actual) == reference


@torch.inference_mode()
def evaluate(checkpoint: Path, *, generate: bool = True, workspace_date: date | None = None) -> dict:
    net, vocab, identity = train.load_verified_checkpoint(checkpoint, torch.device("cpu"))
    net.eval()
    if vocab.version != 3:
        raise ValueError("This experiment requires the v3 pilot.")
    report = {"checkpoint_sha256": identity, "vocabulary_size": vocab.vocab_size,
              "parameters": sum(p.numel() for p in net.parameters()), "generated": generate, "sets": {}}
    if workspace_date:
        report["workspace_date"] = workspace_date.isoformat()
    for name, probes in probe_sets().items():
        if workspace_date:
            probes = {group: nivo_pilot.workspace_rows(rows, workspace_date) for group, rows in probes.items()}
        metrics = nivo_pilot.score(net, vocab, probes)
        metrics["sha256"] = hashlib.sha256(b"".join(serialize(rows) for rows in probes.values())).hexdigest()
        report["sets"][name] = metrics
        if not generate:
            continue
        for group, rows in probes.items():
            exact = programs = 0
            for row in rows:
                prefix = vocab.encode_chat(row[:-1], add_assistant_prompt=True)
                answer = row[-1]["content"]
                target = [*vocab.encode(answer), vocab.eos_token_id]
                output = net.generate(torch.tensor([prefix]), net.config.block_size - len(prefix),
                                      top_k=1, top_p=1.0, eos_token_id=vocab.eos_token_id)
                reply = output[0, len(prefix):].tolist()
                exact += int(reply == target)
                if group.startswith(("python", "affine")) and reply[-1:] == [vocab.eos_token_id]:
                    programs += int(same_program(vocab.decode(reply[:-1]), answer))
            stats = metrics["groups"][group]
            if exact != stats["exact"]:
                raise ValueError(f"Cached and full answer scores disagree on {name}/{group}.")
            if group.startswith(("python", "affine")):
                stats["passed_python_probes"] = programs
    return report


def continue_pilot(
    source: Path, out: Path, steps: int, rate: float, *, refine: bool = False,
    workspace_date: date | None = None, batch_seed: int | None = None,
) -> dict:
    if steps < 1:
        raise ValueError("Expected a positive number of steps.")
    before = digest(source)
    _, parent_vocab = load_checkpoint(source, "cpu")
    if parent_vocab.version != 3:
        raise ValueError("Continuation requires a v3 source checkpoint.")
    rows, _ = examples(refine=refine)
    if workspace_date:
        rows = nivo_pilot.workspace_rows(rows, workspace_date, training=True)
    sampling = ["--batch-seed", str(batch_seed)] if batch_seed is not None else []
    out.mkdir(parents=True, exist_ok=False)
    data, result = out / "train.jsonl", out / "nivo-transfer.pt"
    data.write_bytes(serialize(rows))
    train.main([*sampling, "--warm-start", str(source), "--checkpoint", str(result), "--tokenizer-version", "3",
                "--format", "jsonl", "--corpus", str(data), "--steps", str(steps), "--batch-size", "16",
                "--learning-rate", str(rate), "--supervised-only"])
    _, child_vocab = load_checkpoint(result, "cpu")
    provenance = torch.load(result, weights_only=True, map_location="cpu")["training"]
    if (digest(source) != before or provenance["warm_start_sha256"] != before
            or provenance["corpus_sha256"] != digest(data) or child_vocab.state() != parent_vocab.state()):
        raise ValueError("Source, corpus or token IDs changed during continuation.")
    report = {"training": provenance, "checkpoint_sha256": digest(result)}
    if workspace_date:
        report["workspace_date"] = workspace_date.isoformat()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New training directory.")
    action.add_argument("--evaluate", type=Path, help="New JSON file for generation and exact-match metrics.")
    parser.add_argument("--refine", action="store_true", help="Add word problems and extra starter replay to training.")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--learning-rate", type=float, default=0.00065)
    parser.add_argument("--workspace-date", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Use the same dated compact system prompt protocol as nivo_pilot.")
    parser.add_argument("--batch-seed", type=int, help="Match example sampling across training runs.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluate and (args.refine or args.batch_seed is not None):
        parser.error("--refine and --batch-seed require --out")
    if args.out:
        report = continue_pilot(args.source, args.out, args.steps, args.learning_rate, refine=args.refine,
                                workspace_date=args.workspace_date, batch_seed=args.batch_seed)
        path = args.out / "training.json"
    else:
        report, path = evaluate(args.source, workspace_date=args.workspace_date), args.evaluate
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
