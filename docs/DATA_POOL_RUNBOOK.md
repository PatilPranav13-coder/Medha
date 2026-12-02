# Running Medha Data Pool v1

Run the factory from the repository root on Linux with Python 3.11+ and the pinned backend requirements. The offline path uses the standard library, jsonschema and the repository tokenizer. The private data root must be outside the checkout. All commands below prepare or inspect data.

```sh
export MEDHA_DATA_ROOT=/workspace/medha-data-pool-v1
python -m backend.medha_data_factory pool --mode approved --dry-run
python -m backend.medha_data_factory pool --mode offline
export MEDHA_VERIFICATION_IMAGES=$(python -c 'import json; print(",".join(json.load(open("datasets/data_pool_v1/config.json"))["verification_images"].values()))')
python -m backend.medha_data_factory pool --mode approved --verify-code
```

The default budget selects one paragraph per reviewed URL, four pages in total, at most 300,000 bytes per page and 1,200,000 input bytes in total. It generates 100 tasks, allows 90 seconds of processing and caps the completed release at 4,000,000 bytes. Use `--config PATH` for a smaller sample or a different seed. The exploration ceiling is 1,000 records. Acquisition makes one attempt per selection per invocation. An unavailable source is recorded in the audit. A rights block prevents a fetch. New passage approvals require source-level evidence added to the tracked reviewed selections. Model teachers are disabled.

Interrupted acquisitions reuse hash-checked private checkpoints. An exclusive root lock serializes builders. A run stages under the same filesystem and renames the completed release. Repeating the command against that root verifies the existing release and evidence bindings. An independent offline rebuild is byte-reproducible. A fresh live acquisition records a fresh timestamp. A release digest detects changes relative to its receipt. Keep the receipt in a separately trusted location when distributing internally.

## Inspect a release

A 64-character directory under the data root holds each release. Select the intended one by the mode, config digest and pipeline digest in `release.json`. Running the command again prints the associated manifest.

| Path relative to a release | Contents |
|---|---|
| `config.json`, `source-audit.json` | Effective configuration, catalogue statuses, acquisition plan and blockers |
| `candidates/PRODUCT/SPLIT/{inputs,normalized,verification}.jsonl` | Original inputs, typed records and evidence for review. Includes duplicates. |
| `decisions.jsonl`, `rejections.jsonl`, `quarantine/index.jsonl` | One decision per ID and safe rejection/quarantine indexes |
| `lineage.jsonl` | Source, parent family, record ID, product, partition and decision for impact analysis |
| `sealed/evaluation/test/`, `sealed/eligible/evaluation.jsonl` | Held-out candidates and the deduplicated eligible evaluation selection. Restrict these paths to evaluators. |
| `exports/pretraining/{train,validation}.jsonl` | Approved, attributed documents with explicit top-level split |
| `native/` | Byte-BPE tokenizer, signed 16-bit little-endian token streams, source and split hashes |
| `release.json`, `release.sha256`, `DATASET_CARD.md` | File inventory, counts, hashes, status breakdown, measured tokens, source credits and intended use |

For example, this command lists the descendants of an affected book without opening sealed answers.

```sh
jq -c 'select(.source=="LTX-014")' "$RELEASE/lineage.jsonl"
```

Remove a withdrawn selection from the operator config, apply the catalogue decision and rebuild under a new release. Quarantine downstream copies identified by the lineage index. Use source identifiers and credited underlying authors for attribution. Each admitted document contains its canonical URL, CC BY 4.0 link, digest, retrieval time and change notice. Only four pinned passages have been reviewed for this pilot. The engineering repository registry retains its recorded holds, including unresolved underlying code and file rights. The Stack v2 has no acquisition path here.

## Verification workers

The optional Docker worker runs only during explicit verification. Provision the two images outside the worker. Set the operator allowlist only after checking the pinned digests. A worker must support the requested CPU, PID, memory and swap limits. The CLI checks the Docker daemon before starting candidate code. Supply a fresh data root to collect a new execution-backed release after changing hosts. For restricted storage, `--mode approved --prime-code python` and `--mode approved --prime-code javascript` checkpoint bound passing receipts in separate sessions under the same root and config.

```sh
python -c 'import json; print(*json.load(open("datasets/data_pool_v1/config.json"))["verification_images"].values(),sep="\n")' |
while read -r image; do docker pull "$image" || exit 1; done
export MEDHA_VERIFICATION_IMAGES=$(python -c 'import json; print(",".join(json.load(open("datasets/data_pool_v1/config.json"))["verification_images"].values()))')
MEDHA_POOL_DOCKER_INTEGRATION=1 python -m unittest backend.test_pool_v1.PoolTests.test_real_pinned_python_and_javascript_replays -v
MEDHA_DATA_ROOT=/tmp/medha-pool-verified python -m backend.medha_data_factory pool --mode approved --verify-code
```

The default tests use fakes. The explicit integration test runs the original defect, syntax/build check and repaired implementation with the same regression inputs. Missing Docker or unenforceable limits produce an unavailable receipt. Code lint, type checking, model review and human review are separate fields. Limit worker access to trusted operators with private data roots. Checksums bind evidence to inputs and help detect corruption. A writer with full control of the store can replace both a receipt and its hash.

## Loader contracts

**Pretraining.** Reproduce native preparation in a new directory with the command below. Only training text contributes to the 64,000-byte tokenizer sample; validation receives its own stream. The pilot uses a 280-token Byte-BPE vocabulary, with BOS and EOS around each document. Tokenization preserves document boundaries. The native preparer verifies input status, hashes, unique IDs and cluster partitions. Only the prepared streams and matching tokenizer belong together.

```sh
python -m medha_local_llm.prepare_1b --input "$RELEASE/exports/pretraining/train.jsonl" \
  --input "$RELEASE/exports/pretraining/validation.jsonl" --out "$MEDHA_DATA_ROOT/native-repeat" \
  --vocab-size 280 --sample-bytes 64000
```

**SFT.** Use the starter-pack v1 SFT schema plus `datasets/data_pool_v1/tool-trajectory-v1.schema.json` when a trajectory is present. Its events preserve calls, IDs, arguments, permission outcomes and simulated observations. The final answer, verification and artifact references are explicit. Both simulated tool families produce no file artifacts. Typed shards retain this object. The review queue may contain failed and duplicate records. Admit a row only after validating its decision, evidence, reviewer, quality score, source rights and synthetic mixture.

**Preferences.** Preserve prompt messages and context, chosen and rejected strings, comparison reason and evidence, together with their source and split. The existing human-comparison factory rejects ties. The pilot's solver-generated preference candidates have pending human judgments. The repository has no validated preference-optimization trainer.

**Evaluation.** Only the deduplicated sealed selection is eligible for a future evaluator. Never point tokenizer sampling, training or a teacher at the release directory recursively. Use the two explicit pretraining export paths.

`train.py` reads line-oriented `User: ` and `Medha: ` pairs. The small chat tokenizer has system, user and assistant role markers with one BOS/EOS per conversation. The script uses full-stream next-token loss and random blocks (default length 128). It provides no assistant-only masking, tool role, per-turn end marker, pairwise objective or policy for preserving long structured examples. The pool supplies no lossy text adapter. A future SFT or preference trainer must define role serialization, target masking and overlength rejection or truncation before these products can train a model.

## Quality and scope

The deterministic references cover exact interval counts, a simple resistive circuit, paired data, unit-bearing energy, output format, identified trial evidence, tool-state simulation and invalid-interval preferences. Code checks target one Python and one JavaScript regression family. Registry curriculum targets also cover broader software, research and engineering work. The pilot supplies no paper reproduction, complete application, verified framework, physically validated design or human-approved engineering release.

Privacy checks cover common credentials, contact strings, database URLs, control characters and empty or extreme unbroken lines. The repository ingester also screens file paths for vendor, binary and generated material. Unusual personal data, embedded third-party rights, semantic paraphrases and subtle factual errors need additional review. Five-token Jaccard and exact matching are bounded checks against the listed collections. External benchmark contents require separate admission and registration before they can be checked.

For offline regression checks run `python -m unittest backend.test_pool_v1 backend.test_data_factory -v`. The full workspace commands are in `docs/VALIDATION.md`.
