# Native pretraining and chat supervision

These tools start from random Medha weights. The Python tokenizer learns every merge locally. The optional Rust comparison runs the same Medha merges. Neither path obtains a pretrained model or an external tokenizer.

## Compatibility and data

| Component | Existing artifacts | New runs |
| --- | --- | --- |
| Byte BPE | Version 1 retains the six chat controls, lexical boundaries, merge ranks and serialized IDs. | New runs default to [tokenizer v3](NIVO_TOKENIZER_V3.md). Pass the legacy version explicitly to recreate old data. Existing checkpoints retain their own vocabulary and version. |
| Corpus | The trainer reads signed little-endian 16-bit streams. | New preparation writes signed little-endian 32-bit streams. Each ID occupies four bytes. The supported vocabulary limit is 131,072. |
| Model | Unchanged checkpoint version, parameter names and embedding dimensions. | A new model needs the tokenizer it trained with. The 1B and 1T research presets still use 32,768 entries. |
| Training | A matching original 16-bit checkpoint without an isolation field resumes with its original attention objective. | New runs isolate adjacent documents by default. The raw manifest fingerprint and training settings must match on resume. |

Tokenizer v2 separates code indentation, newlines, punctuation, operator groups, digits in groups of up to three and common mathematical exponents. It adds fill-in-the-middle, tool, reasoning and citation markers. Use `encode_fim(prefix, suffix, middle)` for a supervised code completion or omit the middle for the prompt. Use `encode_chat` with structured roles. Literal marker spellings within message content are ordinary bytes. Never pass untrusted strings through `allow_special_tokens=True`. The presence of a control ID alone establishes no model skill. No image marker is reserved yet.

Keep approved records, reports and checkpoints outside version control. From the repository root, create fresh output directories and include every shard, including held-out examples, in the preparation input.

```sh
python -m medha_local_llm.prepare_1b --input approved.jsonl --input held-out.jsonl --out reports/pretrain-v2 --vocab-size 32768
python -m medha_local_llm.token_stream --input path/to/legacy-stream --out reports/widened
```

The second command is an independent migration for old corpora. It checks the manifest, tokenizer, both streams, hashes, token bounds, framing and source counts. It preserves tokenizer bytes, IDs and provenance. The new manifest records the old manifest digest. Resume existing checkpoints with their original dataset. Widening a file does not add any new learned merges. To learn new controls use fresh preparation and fresh model training. The PyTorch memory map needs a little-endian host.

Use `--tokenizer-version 1` to reproduce lexical boundaries from the older pipeline. For genuinely large corpora the full integrity scan needs a pass over both files. A distributed launcher can skip duplicate scans on other ranks only if it verifies the same immutable data on a trusted rank and fails the entire job on error.

## Loss and attention

`MedhaTransformer.forward` accepts a binary `loss_mask` aligned with the **target** tensor and an integer `ignore_index` (default −100). All labels excluded is an error. For shifted training with T input tokens, supply `document_ids` shaped [batch, T+1] including the final label. Every change begins a new segment. The model excludes predictions across a boundary and blocks attention across segments, even when a later document repeats an earlier label. The pretrainer derives boundaries from trusted BOS IDs. Packed masks use quadratic memory. Measure accelerator use before increasing context.

The shared RoPE table grows geometrically to the configured context. It replaces the previous table on device or dtype changes and adds no state to serialized checkpoints. This change does not extend the trained context window.

## Local training checks

The following commands deliberately use small networks. The first needs a prepared corpus with both training and validation streams longer than 32 tokens. The second uses the repository's starter conversations.

```sh
python -m medha_local_llm.pretrain_1b --data reports/pretrain-v2 --preset tiny --device cpu --sequence 32 --warmup 0 --schedule-steps 10 --steps 3 --save-every 1 --checkpoint reports/tiny-training.pt
python -m medha_local_llm.train --steps 10 --batch-size 2 --n-embed 32 --n-heads 4 --n-kv-heads 2 --n-layers 2 --checkpoint reports/chat-smoke.pt
python -m unittest discover -s medha_local_llm/tests
```

The starter trainer supports one pair per two lines in the original format. For locally authored, authorized multi-turn transcripts, use `--format jsonl --corpus my-training.jsonl` with exactly one object per line. Keep validation and test material separate.

```json
{"messages":[{"role":"user","content":"What is the difference between 31 and 12?"},{"role":"tool_call","content":"subtract(31, 12)"},{"role":"tool_result","content":"19"},{"role":"assistant","content":"The difference is 19."}]}
```

The trainer treats tools as inert text and scores only authored call payloads, assistant responses and the final end token. Each conversation has its own padded row. It rejects overlong examples and refuses accidental checkpoint replacement. A new checkpoint needs a filesystem supporting hard links. Use a fresh path. This small in-memory training command starts from scratch. For a fitting native checkpoint, see [post-training and evidence evaluation](NATIVE_POSTTRAINING.md). Tool authorization and model deployment remain separate operations.

## Tokenizer measurements

Run the Python benchmark directly. For the optional comparison, use an isolated Python 3.11 environment.

```sh
python -m medha_local_llm.benchmark_tokenizer --fixture --out reports/bpe-python.json
python -m venv reports/bpe-tools
reports/bpe-tools/bin/python -m pip install --no-deps --only-binary=:all: -r medha_local_llm/requirements-tokenizer-benchmark.txt
reports/bpe-tools/bin/python -m medha_local_llm.benchmark_tokenizer --fixture --rust --repeats 7 --out reports/bpe-rust.json
```

On Windows replace `reports/bpe-tools/bin/python` with `reports/bpe-tools/Scripts/python.exe`. Replace `--fixture` with repeated `--input path/to/approved.jsonl` to learn from representative records. Ensure the training sample contains enough frequent pairs to reach the requested size. The preparer checks for exact matches to the probes and known duplicate clusters across splits. It cannot rule out every near match.

This local Windows CPU run used Python 3.11.17, seven timed repetitions per domain, warmed encoders, and approximately 4 KiB per timed buffer. Rates are median-based decimal kB/s. The Python and Rust paths share Python pretokenization. The initial fit of 131,072 entries took 7.9423 s. The two smaller vocabularies use prefixes of the same ordered merge table. All 18 comparisons produced identical token IDs and lossless UTF-8 round trips.

| Vocabulary | Probe | Bytes | Tokens | Bytes/token | Python kB/s | Rust kB/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32768 | python | 102 | 58 | 1.759 | 904 | 1661 |
| 32768 | typescript | 66 | 51 | 1.294 | 1124 | 962 |
| 32768 | math | 117 | 97 | 1.206 | 881 | 855 |
| 32768 | science | 100 | 55 | 1.818 | 1357 | 1740 |
| 32768 | hindi | 202 | 89 | 2.270 | 1456 | 2955 |
| 32768 | mixed | 122 | 90 | 1.356 | 990 | 1546 |
| 65536 | python | 102 | 58 | 1.759 | 1855 | 1167 |
| 65536 | typescript | 66 | 51 | 1.294 | 1022 | 655 |
| 65536 | math | 117 | 95 | 1.232 | 637 | 750 |
| 65536 | science | 100 | 52 | 1.923 | 1617 | 1193 |
| 65536 | hindi | 202 | 89 | 2.270 | 2813 | 3691 |
| 65536 | mixed | 122 | 90 | 1.356 | 2321 | 1302 |
| 131072 | python | 102 | 52 | 1.962 | 992 | 759 |
| 131072 | typescript | 66 | 46 | 1.435 | 911 | 1150 |
| 131072 | math | 117 | 94 | 1.245 | 1091 | 928 |
| 131072 | science | 100 | 47 | 2.128 | 1058 | 1690 |
| 131072 | hindi | 202 | 89 | 2.270 | 1749 | 2040 |
| 131072 | mixed | 122 | 88 | 1.386 | 1201 | 1411 |

The 709 bytes of probes used 440, 435 and 416 tokens. The synthetic fitting data includes a large number of different three-letter identifiers, so shorter sequences on these six probes are weak evidence for a vocabulary decision. Results vary with CPU load. Collect real, diverse, rights-cleared samples and evaluate downstream loss and memory cost before changing the presets.

## Controlled supervision experiment

```sh
python -m evals.native_supervision --out reports/native-si-paraphrase.json
```

Compare an untrained model, a model trained on all non-padding targets and a model trained only on assistant responses and EOS. Each pair uses the same initial random parameters, 100 examples, optimizer, tokenization and 300 batches. The 100 test prompts use ten different phrasings for the same ten quantities. Only the training texts fit the tokenizer. A correct response is the exact case-sensitive symbol followed by EOS. The report stores the outcomes, settings and fingerprints for reproduction. This experiment measures phrasing transfer for a closed set of unit symbols. It cannot establish mathematical reasoning, research quality or frontier parity.

### Observed CPU results

These are scores from three random initializations of a 123,328-parameter Medha model using PyTorch 2.15.0+cpu. The scorer requires the canonical token sequence for the expected symbol and a final EOS. The same 100 test items are reused for each seed.

| Seed | Before training | All non-padding targets | Assistant targets only |
| ---: | ---: | ---: | ---: |
| 19 | 0 | 11 | 89 |
| 43 | 0 | 65 | 81 |
| 97 | 0 | 7 | 92 |
| Mean out of 100 | 0 | 27.7 | 87.3 |

A second invocation produced a byte-identical JSON report for all seeds and individual correctness outcomes. The mean difference was 59.7 percentage points using unrounded counts. All three seeds favored the assistant objective, although the baseline varied widely. The experiment isolates loss selection. It does not compare the complete previous application against the new one or measure an independent model baseline. The endpoint served to users did not change.

See the [per-prompt results](evidence/native-si-paraphrase.json) and [per-domain timing data](evidence/tokenizer-compare.json). The ordered outcomes correspond to the order returned by `examples(HELD_OUT)`. Reproduction requires the code and environment versions recorded here. Timing numbers will vary.

## Outstanding verification

Run the vocabulary study on representative licensed technical and multilingual data, then evaluate model quality at matched training compute. Test the same learning objectives on independent tasks. Check native checkpoint compatibility with distributed training before adopting these changes on a cluster. Measure long-context memory and throughput on the actual CUDA hardware. These CPU checks do not validate a distributed run, production latency or model quality at 1B or 1T scale.
