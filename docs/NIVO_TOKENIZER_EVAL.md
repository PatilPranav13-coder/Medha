# Nivo tokenizer comparison

For the follow-up with compact training indexes, more domains and a Japanese and Chinese preset, see [the expanded benchmark](NIVO_TOKENIZER_DOMAINS.md).

Across 406,240 held-out characters, the 32k Unicode tokenizer used **26.4% fewer IDs**. All 15 files decoded exactly at every size in both implementations. Japanese and Simplified Chinese used more IDs at 32k with weight 1. These measurements cover translation strings and Python. They cannot establish model quality or generalize to all domains.

## Before and after

Each cell shows the [previous v2 implementation](https://github.com/PatilPranav13-coder/Medha/blob/de1974657c3ecda3e31bc3a61fb2474cec6fe758/medha_local_llm/tokenizer.py) followed by the new Unicode implementation. Both reached all four requested vocabulary sizes. All training files had weight 1 and the minimum pair frequency was 2.

| Vocabulary | Held-out tokens | Tokens per 1,000 characters | Reduction | BPE fit (seconds) | Encode (seconds) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 247,020 → 214,831 | 608.06 → 528.83 | 13.0% | 20.94 → 14.52 | 0.673 → 0.611 |
| 8,192 | 219,585 → 181,584 | 540.53 → 446.99 | 17.3% | 22.09 → 15.30 | 0.601 → 0.656 |
| 16,384 | 199,780 → 155,816 | 491.78 → 383.56 | 22.0% | 23.52 → 16.87 | 0.669 → 0.636 |
| 32,768 | 186,930 → 137,581 | 460.15 → 338.67 | 26.4% | 30.72 → 17.67 | 0.845 → 0.653 |

One CPU process per implementation ran the sizes in ascending order concurrently on the same Linux host, CPython 3.12.14, Unicode 15.0.0. Fit times measure one run per size from a preloaded snapshot, including splitting and vocabulary construction. Encoding time sums the median of three calls per file, excluding decoding. Timings can vary with system load. The 8k encoding run was slower. Peak resident memory over the four runs rose from 203 MiB to 479 MiB. Live occurrence indexes require extra memory.

## Per-language results

The unit is tokens per 1,000 Unicode code points. A smaller number means fewer tokens. Overall rates use pooled counts. Each row represents one held-out file. Exact text recovery was 100% for every cell, including whitespace.

| Language | Characters | 4k | 8k | 16k | 32k | 32k encode (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 33,989 | 508.3 → 430.5 | 458.4 → 375.2 | 421.0 → 331.2 | 395.9 → 302.5 | 50.0 → 34.3 |
| Hindi | 14,176 | 698.2 → 602.4 | 592.4 → 509.9 | 520.0 → 422.2 | 477.1 → 368.9 | 43.3 → 27.8 |
| Tamil | 15,863 | 930.7 → 544.3 | 898.9 → 450.2 | 885.4 → 373.0 | 876.0 → 309.6 | 14.8 → 43.4 |
| Malayalam | 16,212 | 960.1 → 563.6 | 928.1 → 465.9 | 906.9 → 379.5 | 896.8 → 305.2 | 15.7 → 50.2 |
| Arabic | 8,677 | 790.3 → 752.7 | 691.9 → 640.2 | 595.6 → 530.5 | 526.4 → 443.4 | 22.3 → 21.3 |
| Russian | 37,959 | 561.8 → 514.3 | 477.9 → 420.7 | 405.9 → 345.7 | 359.8 → 292.1 | 150.3 → 75.3 |
| French | 39,820 | 513.6 → 426.1 | 457.6 → 370.9 | 414.3 → 323.6 | 387.0 → 290.0 | 60.5 → 43.0 |
| Japanese | 18,944 | 816.6 → 838.9 | 664.6 → 685.8 | 564.7 → 575.1 | 492.6 → 500.9 | 104.6 → 67.6 |
| Simplified Chinese | 12,942 | 1044.3 → 1093.3 | 856.6 → 891.4 | 741.7 → 762.1 | 660.4 → 676.4 | 88.6 → 45.0 |
| German | 39,020 | 500.6 → 455.3 | 433.2 → 385.4 | 380.1 → 324.9 | 344.3 → 281.6 | 69.6 → 52.1 |
| Spanish | 38,607 | 519.1 → 435.2 | 458.1 → 368.9 | 409.4 → 316.7 | 382.0 → 281.7 | 64.2 → 40.3 |
| Marathi | 13,709 | 664.5 → 617.4 | 554.8 → 507.8 | 478.8 → 425.4 | 421.7 → 358.5 | 58.7 → 34.3 |
| Gujarati | 12,855 | 945.3 → 668.1 | 913.9 → 545.8 | 890.4 → 436.8 | 876.5 → 362.7 | 13.8 → 31.8 |
| Korean | 13,435 | 989.0 → 984.1 | 831.9 → 778.9 | 737.1 → 652.2 | 665.4 → 557.5 | 37.2 → 34.0 |
| Python | 90,032 | 419.6 → 399.7 | 390.3 → 359.4 | 371.3 → 333.5 | 362.0 → 317.2 | 51.0 → 52.3 |

An exploratory 32k fit with `ja` and `zh_CN` weights doubled reduced those rates to 467.8 and 645.3 respectively. It cost 748 extra IDs overall (138,329 total). That choice followed inspection of the scores and needs a fresh validation set before adoption. The default weight stays at 1.

## Reproduce locally

From a checkout containing Git object `de1974657c3ecda3e31bc3a61fb2474cec6fe758`, use the installed Debian Inkscape 1.4-6 gettext catalogs (GNU GPL, see `/usr/share/doc/inkscape/copyright`) and the project's own Python modules. The commands require local inputs and a Git version supporting `--no-lazy-fetch`. Keep the data outside version control.

```bash
python scripts/prepare_tokenizer_benchmark.py /tmp/nivo-bpe
python -m medha_local_llm.eval_tokenizer /tmp/nivo-bpe/manifest.json > /tmp/nivo-results.json
```

The builder hashes normalized English source keys across languages and Python paths for whole-module splits. A SHA-256 remainder of zero modulo ten selects held-out items. It excludes cross-split duplicates of normalized entries. Shared fragments can still occur. English comes from source keys in the French catalog. Python sources come from `backend/app` and `medha_local_llm` excluding test directories at the pinned revision. There were 3,881,553 training code points. The ordered [manifest](NIVO_TOKENIZER.md) training digest was `188029271648b0024076426d3af7cf4efe44c5ae50e47fefc4c71cfa80f0c158`.

For the baseline, use the same evaluator and manifest, substituting the previous tokenizer's `ByteBPETokenizer.train((doc.text for doc in corpus.training), size, version=2, min_frequency=2)` for `corpus.fit`. This comparison assumes all weights are 1.

## Compatibility checks

- Holding the old v2 split fixed, the incremental trainer matched the baseline merge sequences at all four sizes. It also matched the previous trainer on 500 randomized weighted inputs. A separate small full-recount oracle in the unit suite exercises ties and overlapping pairs.
- The v1 science pilot (1,024 entries) and the untagged v2 chat pilot (640 entries) retained their tokenizer states, reserved IDs and identical chat and prompt IDs on 1,146 examples each. Their outputs also matched the old encoder on all 15 held-out files.
- Random chunk boundaries produced the same 137,581 IDs as whole-file encoding with the new 32k vocabulary.
