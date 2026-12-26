"""Compare native loss masks on a small, reproducible SI symbol task."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import chat_batch

# Author-created examples. Facts are deliberately shared across splits. We
# measure transfer to new phrasings, not acquisition of unseen scientific facts.
UNITS = {
    "force": "N", "pressure": "Pa", "frequency": "Hz", "power": "W", "energy": "J",
    "electric charge": "C", "electric current": "A", "voltage": "V", "resistance": "Ω", "capacitance": "F",
}
TRAIN = (
    "Give the SI unit symbol for {}.", "SI symbol for {}?", "What is the SI symbol of {}?",
    "Express {} using its SI symbol only.", "Return just the unit symbol for {} in SI.",
    "Write the SI unit of {} as a symbol.", "For {}, give the SI symbol.",
    "I measured {}. Respond with the SI unit symbol.", "Name the SI unit for {} by symbol.",
    "Fill in the SI unit symbol for {}.",
)
HELD_OUT = (
    "Label an axis for {} with only the SI symbol.", "Which SI symbol belongs next to {}?",
    "For a table of {}, supply only its SI unit symbol.", "Record {} in SI. Symbol alone, please.",
    "My instrument reads {}. Which SI unit symbol goes on its display?",
    "One SI symbol, please, for the quantity {}.", "In a lab report, abbreviate the SI unit of {}.",
    "I need a column header for {}. Send its SI unit symbol only.",
    "Complete with just the symbol in SI for {}.", "Quantity = {}. Unit = ? Use one SI symbol.",
)
STEPS, BATCH, LR = 300, 8, 0.002


def examples(templates: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(template.format(quantity), unit) for template in templates for quantity, unit in UNITS.items()]


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def score(model: MedhaTransformer, tokenizer: ByteBPETokenizer, tasks: list[tuple[str, str]]) -> list[bool]:
    results = []
    for question, answer in tasks:
        context = tokenizer.encode_chat([{"role": "user", "content": question}], add_assistant_prompt=True)
        if len(context) + 6 > model.config.block_size:
            raise ValueError("Evaluation prompt would be truncated.")
        generated = model.generate(torch.tensor([context]), max_new_tokens=6, temperature=1.0,
                                   top_k=1, top_p=1.0, eos_token_id=tokenizer.eos_token_id)
        prediction = generated[0, len(context):].tolist()
        results.append(prediction == [*tokenizer.encode(answer), tokenizer.eos_token_id])
    return results


def run(seeds: list[int]) -> dict:
    train, test = examples(TRAIN), examples(HELD_OUT)
    questions = {q.casefold() for q, _ in train + test}
    if len(questions) != len(train) + len(test) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct prompts and seeds.")
    tokenizer = ByteBPETokenizer.train((s for row in train for s in row), vocab_size=512, version=2)
    conversations = [[{"role": "user", "content": q}, {"role": "assistant", "content": a}] for q, a in train]
    inputs, targets, mask = chat_batch(tokenizer, conversations, 128)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=128, n_embed=64,
                         n_layers=2, n_heads=4, n_kv_heads=2, dropout=0.0)
    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        initial = MedhaTransformer(config)
        batches = torch.randint(len(train), (STEPS, BATCH), generator=torch.Generator().manual_seed(seed + 1))
        results = {"initial": score(initial, tokenizer, test)}
        for name, supervised in [("all_nonpadding", targets.ne(tokenizer.pad_token_id)), ("assistant_only", mask)]:
            # Reuse exact parameters, token IDs, batches and optimization settings.
            model = MedhaTransformer(config)
            model.load_state_dict(initial.state_dict())
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            for rows in batches:
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(inputs[rows], targets[rows], loss_mask=supervised[rows])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            results[name] = score(model, tokenizer, test)
        runs.append({"seed": seed, "passed": {k: sum(v) for k, v in results.items()}, "outcomes": results})
    return {
        "study": "native-si-paraphrase-v1", "device": "cpu", "torch": str(torch.__version__),
        "config": asdict(config), "parameters": sum(p.numel() for p in initial.parameters()),
        "steps": STEPS, "batch": BATCH, "lr": LR, "train_count": len(train), "test_count": len(test),
        "train_sha256": _digest(train), "test_sha256": _digest(test),
        "tokenizer_sha256": _digest(tokenizer.state()), "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19, 43, 97])
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a fresh report path.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = run(args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    for row in report["runs"]:
        print(row["seed"], row["passed"])


if __name__ == "__main__":
    main()
