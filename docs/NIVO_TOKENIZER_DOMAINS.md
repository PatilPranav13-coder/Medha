# Nivo v2 training memory and domain coverage

See the [follow-up on Malayalam, Tamil, Arabic, Japanese and Chinese](NIVO_MULTILINGUAL_V2.md) for larger vocabularies.

At 32,768 entries, the compact trainer reduced peak process memory by **59.2%** with the same data and weights. It produced the same vocabulary. Separately, expanding the corpus and changing its weights saved **26,727 tokens** across 1,106,091 held-out Unicode code points. All 245 files decoded exactly.

[Detailed counts and encoding times by group and vocabulary size](NIVO_TOKENIZER_DOMAINS.csv) · [Using the tokenizer](NIVO_TOKENIZER.md)

## Trainer comparison with identical inputs

The reference is [c3d0f50](https://github.com/PatilPranav13-coder/Medha/blob/c3d0f504cac9ea5dda9553bbc1b8a556ce6ea262/medha_local_llm/tokenizer.py). Both trainers used the expanded 441-file snapshot and the same Japanese, Chinese and Python weights. Numbers are medians of three fresh processes per implementation on a shared Linux CPU host with CPython 3.12.14 and Unicode 15.0.0.

| 32k measurement | Previous trainer | Compact trainer | Change |
| --- | ---: | ---: | ---: |
| Peak RSS at the end of fitting | 519.9 MiB | 212.2 MiB | −59.2% |
| Vocabulary fitting | 22.50 s | 17.27 s | −23.2% |
| Held-out encoding | 1.554 s | 1.425 s | See timing note |

Peak RSS includes the interpreter, file snapshot, word counts, indexes and vocabulary. Measure one size per process. Fitting starts after the files are read. Encoding sums the median of three calls per file, excluding decoding. CPU contention affected timings. The encoder itself is unchanged.

The memory optimization stores packed offsets and validates stale positions when merging. Byte-for-byte vocabulary comparisons matched at 4,096, 8,192, 16,384 and 32,768 entries on identical inputs. Another 1,000 randomized v1/v2 weighted examples matched the reference trainer. Streaming the 245 held-out files at different chunk sizes reproduced all 472,133 IDs of the new 32k vocabulary with no reserved IDs emitted from raw text.

## Compression with different training recipes

All four columns use the same evaluation files. Each value is **tokens per 1,000 Unicode code points**. Lower is better. The last column compares the expanded, balanced recipe with the previous recipe.

- **Previous** uses the original Inkscape and Python training text, 3,881,553 code points, uniform weights.
- **Weights only** uses the same text with the optional `ja-zh-code` preset.
- **Data only** uses 5,863,513 code points including additional Japanese and Chinese translations, scientific papers and English conversations. All weights are 1.
- **Both** uses the expanded data and weights of 3 for Japanese and Chinese, 2 for Python and 1 elsewhere. Each weight multiplies training counts only.

| 32k group | Characters | Previous | Weights only | Data only | Both | Token change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese UI | 18,944 | 500.90 | 463.31 | 509.50 | 463.79 | -7.41% |
| Simplified Chinese UI | 12,942 | 676.40 | 639.24 | 686.14 | 640.16 | -5.36% |
| Japanese chat | 3,963 | 822.61 | 777.44 | 829.67 | 763.31 | -7.21% |
| Chinese chat | 70,443 | 900.91 | 852.33 | 899.96 | 844.29 | -6.29% |
| English chat | 203,109 | 321.02 | 320.87 | 271.55 | 276.73 | -13.80% |
| Python | 90,032 | 317.18 | 314.20 | 316.47 | 313.37 | -1.20% |
| Engineering papers | 422,336 | 543.06 | 542.46 | 497.99 | 500.21 | -7.89% |
| All 19 groups | 1,106,091 | 451.01 | 448.83 | 427.37 | 426.85 | -5.36% |

The preset alone brought both Inkscape rates below the [older pre-Unicode v2 results](NIVO_TOKENIZER_EVAL.md) of 492.6 for Japanese and 660.4 for Simplified Chinese. Those UI holdouts informed earlier balance choices. The Japanese and Chinese chats were separate checks on a new domain.

The extra papers and English conversations account for most of the overall gain. Uniform weights on the expanded data gave the lowest paper and English chat costs. The preset favored Japanese, Chinese and Python. Eleven other UI samples used more tokens than the previous recipe at 32k, including Malayalam (+12.4%), Arabic (+11.3%) and Tamil (+9.9%). Select weights for your workload. The default remains uniform.

| Vocabulary | Previous tokens | Data only | Both | Change from previous | Previous / both encode time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 671,059 | 634,063 | 636,540 | -5.14% | 1.199 / 1.283 s |
| 8,192 | 601,276 | 566,492 | 565,752 | -5.91% | 1.244 / 1.184 s |
| 16,384 | 545,436 | 512,413 | 511,322 | -6.25% | 1.250 / 1.396 s |
| 32,768 | 498,860 | 472,705 | 472,133 | -5.36% | 1.487 / 1.368 s |

These are separate single-process measurements for each size and recipe, run concurrently on the same host. All requested sizes were reached with minimum frequency 2. All groups had 100% exact file recovery at every size. This measures compression and text recovery. The results do not establish changes in model fluency, reasoning or answer quality.

## Sources and separation

- The [original benchmark](NIVO_TOKENIZER_EVAL.md) uses installed Inkscape 1.4-6 catalogs and the project's Python modules at `de19746`. The held-out Python file concatenates whole modules assigned by path. The expanded mix adds local Japanese and Simplified Chinese GIMP 3.0.4-3+deb13u11 catalog translations from the training side of the source-key split. Exact normalized Inkscape translations are excluded. See Debian's Inkscape and GIMP copyright notices for their GNU GPL and component terms.
- The local engineering arXiv shard supplied 24 training papers and eight held-out papers. The builder accepts only records with the exact [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) metadata label, 10,000–100,000 characters each. It groups by arXiv ID without version, then selects whole papers by a deterministic hash. No paper text is distributed here.
- [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) is published under Apache 2.0. The builder takes the first four alternating, reviewed, non-deleted turns from a longest eligible path per prompt, excluding messages flagged synthetic. It reserves all Japanese and Chinese conversations. The English split hashes normalized initial prompts. The sample has 400 English training conversations and 100 English, 22 Japanese and 100 Chinese evaluation conversations. Messages are separated by newlines with no role tokens. The Japanese sample is small.
- Whole-file duplicates are rejected. Similar passages and boilerplate may remain. Training files, conversation text and vocabularies stay out of Git.

## Reproduce from local inputs

Use a checkout containing `de19746` and `c3d0f50`. Supply the paths to the two compressed input files as environment variables. Run the following from the repository root. The scripts do not download data.

```bash
python -m scripts.prepare_tokenizer_domains /tmp/nivo-domains --papers "$PAPERS" --chats "$CHATS"
for n in 4096 8192 16384 32768; do
    for recipe in control uniform balanced; do
        python -m medha_local_llm.eval_tokenizer "/tmp/nivo-domains/$recipe.json" --sizes "$n" > "/tmp/$recipe-$n.json"
    done
done
python -m medha_local_llm.eval_tokenizer /tmp/nivo-domains/control.json --tokenizer-balance ja-zh-code --sizes 32768
```

The generated `balanced.json` sets explicit weights. Applying `--tokenizer-balance ja-zh-code` to `uniform.json` gives the same training digest and vocabulary. For a trainer-only comparison run the following from the same checkout with a fresh Python process for each repetition. It uses the same manifest reader and evaluator with the earlier BPE implementation.

```bash
git --no-lazy-fetch show c3d0f50:medha_local_llm/tokenizer.py > /tmp/nivo-domains/before.py
python - <<'PY'
import runpy
from medha_local_llm import tokenizer_corpus as corpus
from medha_local_llm.eval_tokenizer import main

reference = runpy.run_path("/tmp/nivo-domains/before.py")
corpus.pretokenize = reference["pretokenize"]
corpus.learn_bpe = reference["learn_bpe"]
main(["/tmp/nivo-domains/balanced.json", "--sizes", "32768"])
PY
```

| Input or output | SHA-256 |
| --- | --- |
| Local `00000_arxiv-papers.jsonl.gz` | `af8b5379a50dfe77974d03218c586311b5fcb46e841ca821cf7e15662437c73b` |
| OASST1 `2023-04-12_oasst_ready.trees.jsonl.gz` | `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7` |
| Balanced training snapshot | `12ecc30bd79d215aa6bfb0e0d9db42cd647448fec936c61b34ea7fa0d2464d6c` |
| Held-out snapshot across recipes | `bd12db86a72b32f9f607b09fc44e421e41f81f257299dc44cc47d08497d2686d` |
| Compact JSON 32k balanced vocabulary | `6f31ec11a08b1f7d88c6771f8226b8958bfa81d4ab58f520b2dbc289a8ef5e23` |
