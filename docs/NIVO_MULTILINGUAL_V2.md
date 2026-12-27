# Nivo multilingual tokenizer v2

All five target languages used fewer tokens with the new profile at each of the three vocabulary sizes. The same held for the separate Japanese and Chinese conversations and all five GTK and GLib samples. **All vocabularies reached their requested sizes. All 250 files decoded exactly.**

[CSV with before and after counts for all 24 groups](NIVO_MULTILINGUAL_V2.csv) · [Training and compatibility](NIVO_TOKENIZER.md)

## Before and after on the original benchmark

Each cell shows tokens per 1,000 Unicode code points, **previous → new**. Lower is better. The comparison uses the same training and held-out text. Only the learning weights and encoding method change. The first five rows are Inkscape translations.

| Group | 32,768 | 65,536 | 131,072 |
| --- | ---: | ---: | ---: |
| Malayalam | 342.96 → 292.75 | 287.63 → 249.26 | 261.84 → 238.71 |
| Tamil | 340.23 → 295.66 | 289.42 → 257.20 | 268.80 → 249.76 |
| Arabic | 493.49 → 429.99 | 421.11 → 373.29 | 389.65 → 352.31 |
| Japanese | 463.79 → 460.09 | 423.09 → 421.08 | 398.38 → 395.69 |
| Simplified Chinese | 640.16 → 629.19 | 587.47 → 586.39 | 557.95 → 555.79 |
| Japanese chat | 763.31 → 757.76 | 724.96 → 721.42 | 703.00 → 699.22 |
| Chinese chat | 844.29 → 830.97 | 786.01 → 785.57 | 767.91 → 767.17 |
| English chat | 276.73 → 279.23 | 260.68 → 261.82 | 253.43 → 252.82 |
| Engineering papers | 500.21 → 501.70 | 491.02 → 491.99 | 487.47 → 487.35 |
| Python | 313.37 → 312.68 | 308.20 → 307.87 | 306.61 → 305.67 |

The previous profile was `ja-zh-code` at [ddd4229](https://github.com/PatilPranav13-coder/Medha/commit/ddd422984c672cbd9582fe4a077b568a5fb8e272). The new `multilingual-v2` profile multiplies Malayalam, Tamil, Arabic and Python counts by 3, Japanese by 4 and Chinese by 5. Other training groups have weight 1. Neither profile weights evaluation text.

The earlier [32k uniform result before domain expansion](NIVO_TOKENIZER_DOMAINS.md) used 4,948 Malayalam, 4,911 Tamil and 3,847 Arabic tokens. The new 32k counts are 4,746, 4,690 and 3,731. This recovers the previous losses in all three groups.

### Why change the encoder?

The old encoder applies merges in rank order. A single early merge can block two other merges. Given rules for `bc`, `ab` and `cd` in that order, the old encoder splits `abcd` into `a`, `bc`, `d`. The new encoder can use `ab`, `cd`. It computes the minimum-token suffix at each byte offset within the same Unicode piece. Byte fallback guarantees a path, and control IDs are never candidates. A new state tag preserves the behavior of previously trained checkpoints.

Weights alone left some small regressions. At 128k the previous profile used 54,094 Chinese chat tokens. The new weights with ranked merging used 54,111. With the same new merge table, shortest encoding used 54,042. This is a small improvement on this sample.

### Corpus totals, time and memory

The totals below cover the **original 245 files** and 1,106,091 code points. They exclude the additional five samples. Entries show previous → new.

| Vocabulary | Total tokens | Change | Fit (s) | Peak RSS (MiB) | Encode (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 472,133 → 472,277 | +0.030% | 17.16 → 17.08 | 213.2 → 209.7 | 1.336 → 0.966 |
| 65,536 | 448,328 → 448,835 | +0.113% | 18.12 → 17.85 | 213.5 → 210.3 | 1.489 → 0.986 |
| 131,072 | 438,565 → 437,932 | -0.144% | 21.00 → 21.07 | 218.1 → 221.8 | 1.435 → 0.962 |

32k and 64k used slightly more tokens overall. English conversations and scientific papers contributed to the increase. Other translation groups also show trade-offs. The largest increases were Marathi at 32k (+4.66%) and 64k (+3.44%) and Korean at 128k (+2.97%). With the new recipe, 64k saved 4.96% over 32k, and 128k saved a further 2.43% over 64k. The model's embedding and output dimensions grow with vocabulary size. Compare the memory cost and model quality before deployment. These are tokenizer measurements.

One fresh process per profile and size ran on a shared Linux CPU host with CPython 3.12.14 and Unicode 15.0.0. The two profiles ran concurrently. Fit time excludes file loading. Peak process RSS at fit completion includes the loaded text and interpreter. Encoding time sums median times from three calls per file and excludes decoding. Timings are indicative and can vary with host load.

## Additional evaluation after choosing the profile

The original Inkscape and chat samples informed profile selection. To check transfer, we froze the recipe and evaluated another 425,067 characters of installed GTK 3 and GLib translations. The builder skips untranslated strings and removes duplicates by comparing NFC-normalized, whitespace-collapsed entries against existing lines and previous selections. Similar phrases and overlapping passages can remain. Each language contributes one new file, with no contribution to training.

| Language | 32k fewer tokens | 64k fewer tokens | 128k fewer tokens |
| --- | ---: | ---: | ---: |
| Malayalam | 9.76% | 11.37% | 6.34% |
| Tamil | 10.24% | 10.14% | 6.41% |
| Arabic | 9.86% | 11.30% | 9.70% |
| Japanese | 1.05% | 0.81% | 1.14% |
| Simplified Chinese | 1.61% | 0.21% | 0.35% |

These extra samples are UI translations. They do not measure everyday Malayalam, Tamil or Arabic conversations. Japanese and Chinese improvements at the larger sizes are modest and specific to these samples.

## Reproduce

Use the [original local inputs and licenses](NIVO_TOKENIZER_DOMAINS.md), plus the installed Debian catalogs for `libgtk-3-common` 3.24.49-3 and `libglib2.0-data` 2.84.4-3~deb13u5. See the package copyright files for LGPL and component terms. All preparation and evaluation scripts operate on local files.

```bash
python -m scripts.prepare_tokenizer_domains /tmp/nivo-languages --papers "$PAPERS" --chats "$CHATS" --transfer
python -m scripts.compare_tokenizer_profiles /tmp/nivo-languages/transfer.json > comparison.csv
```

The comparison runs both profiles at all three sizes and exits unsuccessfully on an underfilled vocabulary, a round-trip error or an increase for any target language or transfer sample. Use `uniform.json` for the original measurements. Explicit weights in `balanced.json` would override the preset. Use this command per profile and size in separate processes for memory and timing.

```bash
python -m medha_local_llm.eval_tokenizer /tmp/nivo-languages/uniform.json --tokenizer-balance multilingual-v2 --sizes 65536 --repeats 3
```

Both profiles use a minimum weighted pair frequency of 2. Ordered held-out SHA-256 was `bd12db86a72b32f9f607b09fc44e421e41f81f257299dc44cc47d08497d2686d` for the original 245 files and `3f75c618c2414fc4f990e53431701fdcb2f390895e0433e7c8c694364ebe8465` including transfer files.

## Large-ID checks

At each size, a small randomly initialized one-layer CPU Transformer saved and reloaded the tokenizer, reproduced its forward output exactly and returned a finite loss on high IDs. The largest ordinary IDs observed during streaming checks were 32,752, 65,512 and 131,053. All files matched whole-string encoding and contained no reserved IDs from raw text. These checks used Python integer IDs and PyTorch long tensors. The legacy signed 16-bit pretraining writer and fixed 32k research presets remain limited to 32k.
