# Nivo Phase 1 • Reasoning, arithmetic and preparation for 100M

The [100-layer parent](NIVARU_RETENTION.md) remains intact. This opt-in CPU experiment changes how the integrated model answers a restricted set of prompts. No production defaults or services change.

## What learned

The 13,025,861-parameter parent includes its existing reference path. Start a separate Transformer from copies of its last eight decoder blocks. Add input embeddings, layer normalization and a prediction head. Train all 823,861 parameters of this branch, including attention and feed-forward projections in each copy. A separate four-way classifier adds 98,428 parameters. The full research checkpoint has 13,948,150 parameters. The original decoder still has 100 layers.

- Generate 6,548 normalized contexts locally, with 16, 124, 762 and 5,646 examples of one through four facts respectively. Each fact encodes subject equality, attribute equality and polarity relative to the question. The target is Yes, No or Unknown. With three or four facts, hash the complete context before varying the question polarity. Keep 774 examples for validation and 770 for testing. Short patterns are training material. Exclude contradictory premises from training.
- Teach the entire 100-entry single-digit multiplication table. During each of 650 AdamW steps draw 48 context examples and 48 digit pairs with replacement. Increase the maximum fact count by stage, revisit shorter contexts and clip gradient norms at 2. Use seed 1701, rate 0.0015 and a cosine schedule down to 0.00015. Select by validation coverage and loss subject to correct, confident primitive products. Step 650 won. Validation cross-entropy fell from 4.7628 to 0.000844. The trained branch classified 770/770 held-out patterns correctly before verification. That split measures combinations of known features.
- Train the operation reader for 240 steps on 450 authored English requests using seed 1702. Replace numeric values with placeholders and use words, bigrams and positions relative to the two operands. Learn multiplication, either order of division and declining the request. Its 450/450 training result measures fit only.
- Compare every one of the 1,016 parent state tensors for exact equality. Require changes to attention and feed-forward weights in all eight copies. Check finiteness, protect existing output paths, and reload the saved checkpoint and tokenizer.

Arithmetic combines trained digit products, explicit place values, the parent's learned carry and borrow transitions and a bounded long division loop. Supported examples include multiplication, equal groups plus extra items, exact division and integer solutions to `ax + b = c` with positive `a`. Numeric inputs in the explicit grammar are limited to six decimal digits. The grammar also handles short English evidence questions and negation. Unrecognized requests follow the inherited path.

The controller parses text and performs symbolic operations. An independent checker can reject a wrong result for the chosen interpretation. It never fills in a replacement answer. It cannot guarantee the interpretation was correct. The fallback generator may still answer incorrectly. The base language model's weights are unchanged.

## Measured results

Each score below uses complete greedy responses through the end marker. Compare rows separately. Some probes overlap and some use closely related synthetic wording.

| Suite | Parent | Phase 1 |
| --- | ---: | ---: |
| Direct, negated and distracting facts | 42/108 | 108/108 |
| New arithmetic, 24 in each of five categories | 0/120 | 120/120 |
| Prior equal-group word problems | 0/48 | 48/48 |
| Prior polarity and wording checks | 43/72 | 72/72 |
| Prior independent evidence set, now reused | 49/72 | 72/72 |
| Development questions beyond the original grammar | 0/12 | 5/12 |
| Additional questions written after fitting | 2/24 | 11/24 |

The new arithmetic questions use held-out combinations of operands and familiar templates. All 120 numerical proposals and all 108 structured evidence proposals were correct before verification. Names and attributes vary, but the encoded inputs for the short facts can recur in training.

An initial run without the operation reader scored 0/12 on the development questions. The first reader also misinterpreted an unknown factor as ordinary multiplication. An intent guard now declines that form. The 24 additional examples scored the same before and after that guard. They include 3/6 multiplication, 4/6 division, 4/6 evidence and 0/6 broader math tasks. The new path intercepted 0/12 unrelated controls. Keep these examples as regression cases and collect a fresh holdout for future iterations.

A separate numerical stress test bypasses language interpretation and generation. Seed 74151 covers 240 products with operands from one to six digits, 120 exact divisions and 120 linear equations. The specialist proposed the correct result in 480/480 cases before checking, and declined all 120 additional non-integral divisions. Some inputs repeat. This test covers the numerical path only.

## Retention

Each checkpoint generated its own chat history. On 1,050 earlier conversation, name, tutoring and multilingual instruction cases the parent solved 902, the candidate solved 902, and none of the 902 previously correct cases were lost. The same 148 cases still failed. This includes eight languages. The 63 earlier reasoning examples stayed at 63/63. More difficult conversations remain weak at 9/15 individual turns and 1/5 complete chats. Loose reasoning questions stayed at 3/8.

The separate depth audit found identical counts in every group, including 120/120 under/over list programs, 120/120 other list programs and 74/80 engineering equation variants. The original fixed-history score was 2,141/2,281 for both. That score conditions on reference history and excludes the additional old-first, new-first and different-wording sets, which also had unchanged group totals. The depth audit compares group counts and cannot rule out individual substitutions. None of these checks guarantees preservation on arbitrary requests.

## Reproduce

Use the pinned local-model environment and run from the repository root. Get the v6 parent from the prior unpublished draft and the evaluation scripts and scores from this experiment's unpublished draft. Keep all supplemental scripts in one directory outside the checkout. Verify each draft's `SHA256SUMS` in its own directory. The repository contains no weights.

| File | SHA-256 of the measured checkpoint |
| --- | --- |
| `nivaru-retained.pt` | `f5db1b65ba5af228db83b426e98868ac1e080b347751ed3ee657fbdf37777e92` |
| `nivaru-intelligence.pt` | `77dedf531e63378e0f502e823b0d609c0c4bed23aabb533da0cc9288d306cc12` |

```bash
export PYTHONPATH="$PWD"
parent=/path/to/prior/nivaru-retained.pt
assets=/path/to/phase1
out=$(mktemp -d)
model="$out/nivaru-intelligence.pt"
python -m medha_local_llm.train_phase1 "$parent" --out "$model" > "$out/training.json"
python -m scripts.audit_phase1 "$parent" > "$out/baseline.json"
python -m scripts.audit_phase1 "$model" --baseline "$out/baseline.json" > "$out/phase.json"
python -m scripts.audit_phase1_arithmetic "$model" > "$out/arithmetic.json"
python -m scripts.audit_phase1_transfer "$parent" > "$out/before_transfer.json"
python -m scripts.audit_phase1_transfer "$model" > "$out/after_transfer.json"
python -m scripts.audit_depth "$parent" > "$out/prior_depth.json"
python -m scripts.audit_depth "$model" > "$out/depth.json"
python "$assets/retention.py" "$parent" "$model" > "$out/retention.json"
python -m scripts.audit_reasoning "$model" > "$out/reason.json"
for suite in fresh unseen holdout repeated; do
    python "$assets/$suite.py" "$model" > "$out/$suite.json"
done
python -m scripts.gate_phase1 "$assets/nivaru-phase1-scores.json"
```

To check a new run, combine the individual JSON results under their file stems and run the same gate on that file. It compares the recorded checkpoint hashes and prompt identities, checks prior category counts, and rejects lost individual exact answers on the paired suites. Only compare files from the same run.

```bash
python - "$out" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
scores = {p.stem: json.loads(p.read_text()) for p in root.glob("*.json") if p.stem != "scores"}
(root / "scores.json").write_text(json.dumps(scores))
PY
python -m scripts.gate_phase1 "$out/scores.json"
```

## Separate 100M pretraining check

The `research-100m` preset has 98,997,900 parameters. It uses 100 blocks of width 300, ten query heads, two KV heads, a 2,048-token context and tied embeddings for the 8,192-token v3 tokenizer. FP32 weights occupy 395,991,600 bytes. Budget at least 1,583,966,400 bytes for FP32 weights, gradients and two optimizer states, plus activations, workspaces and runtime overhead.

The fixture reuses the parent's tokenizer and project-authored text. Its 3,525 training documents contain 116,592 tokens and 567 validation documents contain 18,068. The wider model initializes from scratch. These commands exercised two CPU steps with 32 tokens each, including a restart, model-only export and reload. Validation loss was 8.9649 then 8.9979. The reloaded export produced finite logits of shape `[1, 3, 8192]`. Neither model quality nor full-context training throughput can be inferred from this check.

```bash
python -m medha_local_llm.research_100m --prepare-from "$parent" --out "$out/data"
args=(--preset research-100m --data "$out/data" --device cpu --checkpoint "$out/100m.pt"
      --sequence 32 --accumulate 1 --eval-batches 2 --schedule-steps 10 --warmup 1 --seed 1701)
python -m medha_local_llm.pretrain_1b "${args[@]}" --steps 1
python -m medha_local_llm.pretrain_1b "${args[@]}" --steps 2 --resume "$out/100m.pt" --export "$out/export.pt"
python - "$out/export.pt" <<'PY'
from pathlib import Path
import sys
import torch
from medha_local_llm.model import load_checkpoint

m, tok = load_checkpoint(Path(sys.argv[1]), "cpu")
assert sum(p.numel() for p in m.parameters()) == 98_997_900
with torch.inference_mode():
    y = m(torch.tensor([[tok.bos_token_id, 35, 12]]))[0]
    assert y.shape == (1, 3, 8192) and torch.isfinite(y).all()
PY
```

Before scaling, prepare a much larger licensed general corpus with deduplicated train, validation and test splits. Measure long-context memory, resume and throughput on actual target hardware. Retain multilingual and coding evaluations and test word problems from independent authors. No external training text, hosted inference, paid compute or long pretraining run was used here.
