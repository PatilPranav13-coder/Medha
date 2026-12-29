# Nivo native tokenizer

Use the tokenizer stored with the checkpoint. A model trained with version 1 must keep its original merge table and role IDs. Changing the vocabulary changes the meaning of the embedding rows. The name change alone requires no retraining.

## Choosing a version for a new run

New Python API calls, supervised chat, tokenizer evaluation and pretraining preparation default to **v3**. [Read the decision, per-language measurements and pilot results](NIVO_TOKENIZER_V3.md). A warm start uses the checkpoint vocabulary and rejects an explicitly conflicting version. Use `version=1` or `version=2` (CLI `--tokenizer-version`) to reproduce the original untagged formats. Use a fresh output path. New 32-bit token streams support up to 131,072 IDs. The optional V1 stream format in `prepare()` limits the vocabulary to 32,768. See [native training](NATIVE_TRAINING.md) for compatibility and migration checks.

| Stored state | Boundaries | Minimum vocabulary |
| --- | --- | ---: |
| v1 | Original unbounded regular expression | 262 |
| v2 without a splitter field | Original v2 code and Devanagari pattern | 271 |
| v2 with `"splitter": "unicode"` | Space-prefixed words and Unicode marks, ranked merges | 271 |
| v2 with `"splitter": "unicode-shortest"` | Same boundaries, fewest ordinary tokens per piece | 271 |
| v3 | Unicode words, grouped code punctuation, shortest encoding | 271 |

The v3 encoder uses the minimum number of ordinary IDs per piece and groups adjacent ASCII punctuation except underscores. A single preceding space can join a punctuation run. Decimal groups and line breaks stay separate. The v2 Unicode variants remain available via `version=2, unicode_v2=True` and `version=2, shortest=True` respectively.

The loader preserves the original state on re-save. Update readers before deploying newly tagged vocabularies. Earlier readers can ignore the extra field and split text incorrectly. Never add the tag by hand to an existing model.

The minimum covers 256 bytes and all reserved IDs. It learns zero merges. Smaller requests raise an error. The standalone upper limit is 131,072. BPE can stop below the requested size when too few pairs meet the frequency threshold.

The Unicode splitter groups the final ordinary space with the next word, so `"    if"` splits into `"   "` and `" if"`. It keeps combining marks (Mn, Mc and Me) and ZWJ/ZWNJ with letters across scripts. It separates tabs, CRLF, underscores, common operators and groups of up to three digits. It handles common joined emoji and flag pairs. This is a bounded lexical split, with no guarantee of full Unicode grapheme segmentation. Very long clusters can cross the 256-code-point limit. The installed Python Unicode database determines character classes. Pin the Python runtime to reproduce boundaries exactly.

The tokenizer preserves original UTF-8 without normalization. The separate pretraining stream writer retains its existing input normalization.

```python
from medha_local_llm.tokenizer import ByteBPETokenizer

text = "ΔT = 12.5  # तापमान\r\n"
tok = ByteBPETokenizer.train([text] * 4, version=3)
assert tok.count_tokens(text) == len(tok.encode(text))
assert "".join(tok.iter_decode(tok.iter_encode(text))) == text
assert ByteBPETokenizer.from_state(tok.state()).encode(text) == tok.encode(text)
```

Use `encode_chat` and `encode_fim` to place control IDs around untrusted text. Keep `allow_special_tokens` disabled for message content, documents, and tool results. Literal tag spellings remain ordinary text. Tokenization does not authorize tools.

Use `iter_encode` to write a document's IDs without constructing a full list. It accepts one complete string. Encoding arbitrary substrings independently can change merge boundaries. Use `iter_decode` on the sequence of generated IDs so UTF-8 characters split across tokens are buffered until complete. Invalid bytes follow the replacement behavior of `decode`.

## Streaming and supervised chat

Use `iter_encode_chunks(chunks)` with decoded text from **one document**. Versions 2 and 3 buffer up to 256 undecided characters between chunks. It waits for enough context to distinguish a complete word, digit group, operator or CRLF. Tokens for trusted roles must come from chat formatting. Delimiter spellings in the stream are ordinary text.

```python
with open("notes.txt", encoding="utf-8", newline="") as source:
    chunks = iter(lambda: source.read(8192), "")
    count = sum(1 for _ in tok.iter_encode_chunks(chunks))
```

`encode_tail(text, limit)` returns a suffix of at most `limit` ordinary IDs, dropping IDs that would start the decoded prompt inside a UTF-8 character. The development server uses this when reserving response space.

`encode_training_chats` yields one conversation at a time with a Boolean mask aligned to `ids[1:]`. The mask marks assistant and authored tool-call content plus the final EOS. Role tokens, tool output and prompts remain context only. A bounded piece cache is shared only within that iterator. Pass validated training examples from one corpus. Never pool independent users' requests in a training iterator.

See [the v2 chat pilot](NIVO_CHAT_PILOT.md) for training, evaluation and replay.

## Train and evaluate on local files

See [the 32k, 64k and 128k comparison](NIVO_MULTILINGUAL_V2.md) and [the earlier domain benchmark](NIVO_TOKENIZER_DOMAINS.md).

Create a JSON manifest next to UTF-8 text or source files. Each label can identify a language or code domain. Relative paths resolve from the manifest directory.

```json
{
  "en": {"train": ["en.txt"], "heldout": ["en-test.txt"]},
  "hi": {"weight": 2, "train": ["hi-a.txt", "hi-b.txt"], "heldout": ["hi-test.txt"]},
  "python": {"train": ["sample.py"], "heldout": ["different.py"]}
}
```

`weight` is a positive integer, default 1. Weight 2 doubles all training counts for that language without duplicating the files. Larger files still contribute more text. Held-out files are optional for training, required per language for evaluation and always scored once regardless of weight. The loader rejects duplicate whole files after NFC, line-ending and outer whitespace normalization. It does not detect overlapping passages or translations. Make the split by source before preparing the files. The corpus snapshot stays in RAM. Packed integer arrays hold positions instead of a Python set per pair. A removed position is skipped when its previous pair is selected. No change to the saved format or encoder is needed.

To score a domain that has no training data, give its entry only a `heldout` list. At least one other entry needs training files. Separate SHA-256 digests identify the ordered training files with weights and the ordered evaluation files without weights.

### Multilingual v2

Select `--tokenizer-version 2 --tokenizer-balance multilingual-v2` for a **new v2 vocabulary**. It weights the labeled Malayalam (`ml`), Tamil (`ta`), Arabic (`ar`) and Python groups by 3, Japanese (`ja`) by 4 and Chinese (`zh`) by 5. Other labels keep weight 1. Explicit manifest weights override these defaults. Start with an unweighted manifest such as `uniform.json` from the benchmark builder.

```bash
python -m medha_local_llm.eval_tokenizer mix.json --tokenizer-version 2 --tokenizer-balance multilingual-v2 --sizes 32768 65536 131072
python -m medha_local_llm.tokenizer_corpus mix.json --tokenizer-version 2 --tokenizer-balance multilingual-v2 --vocab-size 65536 --output vocab64.json
```

The profile changes encoding as well as training weights. Within each lexical piece it chooses the shortest sequence of byte and learned IDs spelling the input exactly. If two paths are equally short, it prefers the longer first token, then the earlier ID for equal bytes. It cannot select a role ID. With the same vocabulary, this takes at most as many tokens as ranked merging. Separately, changing the training weights can increase another language's token count.

Use `ByteBPETokenizer.train(texts, 65536, version=2, shortest=True)` to select this encoding without language weighting. Existing checkpoint IDs are preserved by loading their saved state. Upgrade the reader before loading the new `unicode-shortest` tag. The previous reader rejects this tag. Never retag a trained model.

Use Python integer IDs or `torch.long` for the large vocabularies. The separate signed 16-bit pretraining stream format and 32k research presets keep their original limits.

### Japanese, Chinese and code

For a new vocabulary trained from a labeled corpus, add `--tokenizer-balance ja-zh-code`. This preset gives three times the frequency to `ja` and `zh` files and twice the frequency to `python`. It recognizes tags such as `ja-JP`, `zh_CN` and `zh-Hant`. Use explicit weights for other labels. Any explicit `weight` wins, including 1. With no preset, unspecified weights remain 1. A fixed vocabulary has a limited number of merges, so compare the results on every language that matters to your application.

```bash
python -m medha_local_llm.tokenizer_corpus mix.json --vocab-size 32768 --tokenizer-balance ja-zh-code --output balanced.json
python -m medha_local_llm.eval_tokenizer mix.json --tokenizer-balance ja-zh-code --sizes 32768 > balanced-results.json
```

For peak memory comparisons run one size per fresh process. `process_peak_bytes_after_fit` is the process high-water mark in bytes immediately after fitting. It includes interpreter and corpus memory, as well as all previous sizes if the same process ran several. Linux and macOS report this metric. Other platforms return null.

### Default weights

```bash
python -m medha_local_llm.tokenizer_corpus mix.json --vocab-size 8192 --output vocab.json
python -m medha_local_llm.eval_tokenizer mix.json --sizes 4096 8192 16384 32768 --repeats 3 > results.json
```

Neither command starts model training or downloads data. The first creates a new file and refuses to overwrite one. Load it with `ByteBPETokenizer.from_state(json.loads(path.read_text()))`. The second fits a fresh tokenizer per size and reports actual vocabulary size, fit time, per-language encoding time, tokens per 1,000 Unicode code points and the fraction of files decoded exactly. It exits unsuccessfully on a round-trip failure. See the [original multilingual comparison](NIVO_TOKENIZER_EVAL.md) and the [expanded evaluation](NIVO_TOKENIZER_DOMAINS.md).

In the supervised chat trainer, `--tokenizer-corpus mix.json` fits BPE from the training files while `--corpus` still supplies model examples. Use the same `--tokenizer-balance` flag with `--tokenizer-corpus` to select a preset. Without a manifest, BPE learns from training messages as before. A warm start always reuses the saved tokenizer and rejects a replacement manifest.

## Historical CPU check

The following numbers describe the previous v2 boundaries. See the [held-out comparison](NIVO_TOKENIZER_EVAL.md) for the Unicode splitter.

At revision `de19746`, run `python -m medha_local_llm.bench_tokenizer_paths`. The script fits a deterministic 518-entry vocabulary on synthetic samples, checks round trips, records ID digests, and measures the median of seven warmed encoding calls. The count probe measures peak Python allocations during prompt sizing with the input and vocabulary already loaded. It does not measure total process memory.

Two local runs used the same script on the [native draft](https://github.com/PatilPranav13-coder/Medha/blob/f82f0e2521b48c5b57e19274b804d88e131dbb87/medha_local_llm/tokenizer.py) and `de19746`, reversing the order on the second run. ID digests matched for all six version and fixture combinations.

| Version 2 fixture | Draft | de19746 |
| --- | ---: | ---: |
| Mixed code and multilingual text, 35,040 bytes | 10.32–12.51 ms | 7.72–9.33 ms |
| Synthetic long identifiers, 20,543 bytes | 360.67–367.41 ms | 22.57–24.35 ms |
| Repeated patterns, 15,420 bytes | 6.28–7.13 ms | 1.47–1.70 ms |
| Count 505,000 IDs in 730,000 bytes | 4,355,278 bytes | 8,250 bytes |

Version 1 mixed-text timings varied in both directions. The longest identifiers benefit most from updating neighboring pairs in a priority queue. These synthetic measurements do not establish changes in answer quality or end-to-end model throughput.
