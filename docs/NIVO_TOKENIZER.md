# Nivo native tokenizer

Use the tokenizer stored with the checkpoint. A model trained with version 1 must keep its original merge table and role IDs. Changing the vocabulary changes the meaning of the embedding rows. The name change alone requires no retraining.

## Choosing a version for a new run

Both training commands default to version 1 for compatibility. Pass `--tokenizer-version 2` to `python -m medha_local_llm.train` or `python -m medha_local_llm.prepare_1b` for a new v2 run. Use a new output directory or checkpoint path. The preparation command still writes signed 16-bit streams and rejects more than 32,768 IDs. The standalone tokenizer supports up to 131,072 IDs.

Version 2 separates indentation, line endings, underscores, common operators, and groups of up to three digits. It keeps Devanagari combining marks with words. These boundaries help preserve the structure of calculations and code. They can also increase the number of tokens. The tokenizer itself preserves UTF-8 without normalization. Corpus preparation retains its existing newline and NFC normalization.

```python
from medha_local_llm.tokenizer import ByteBPETokenizer

text = "ΔT = 12.5  # तापमान\r\n"
tok = ByteBPETokenizer.train([text] * 4, version=2)
assert tok.count_tokens(text) == len(tok.encode(text))
assert "".join(tok.iter_decode(tok.iter_encode(text))) == text
assert ByteBPETokenizer.from_state(tok.state()).encode(text) == tok.encode(text)
```

Use `encode_chat` and `encode_fim` to place control IDs around untrusted text. Keep `allow_special_tokens` disabled for message content, documents, and tool results. Literal tag spellings remain ordinary text. Tokenization does not authorize tools.

Use `iter_encode` to write a document's IDs without constructing a full list. It accepts one complete string. Encoding arbitrary substrings independently can change merge boundaries. Use `iter_decode` on the sequence of generated IDs so UTF-8 characters split across tokens are buffered until complete. Invalid bytes follow the replacement behavior of `decode`.

## CPU check

Run `python -m medha_local_llm.bench_tokenizer_paths`. The script fits a deterministic 518-entry vocabulary on synthetic samples, checks round trips, records ID digests, and measures the median of seven warmed encoding calls. The count probe measures peak Python allocations during prompt sizing with the input and vocabulary already loaded. It does not measure total process memory.

Two local runs used the same script on the [native draft](https://github.com/PatilPranav13-coder/Medha/blob/f82f0e2521b48c5b57e19274b804d88e131dbb87/medha_local_llm/tokenizer.py) and the new code, reversing the order on the second run. ID digests matched for all six version and fixture combinations.

| Version 2 fixture | Draft | New |
| --- | ---: | ---: |
| Mixed code and multilingual text, 35,040 bytes | 10.32–12.51 ms | 7.72–9.33 ms |
| Synthetic long identifiers, 20,543 bytes | 360.67–367.41 ms | 22.57–24.35 ms |
| Repeated patterns, 15,420 bytes | 6.28–7.13 ms | 1.47–1.70 ms |
| Count 505,000 IDs in 730,000 bytes | 4,355,278 bytes | 8,250 bytes |

Version 1 mixed-text timings varied in both directions. The longest identifiers benefit most from updating neighboring pairs in a priority queue. These synthetic measurements do not establish changes in answer quality or end-to-end model throughput.
