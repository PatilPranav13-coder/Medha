# Nivo tokenizer v3

At 32,768 entries, v3 saved **728,353 tokens (33.18%)** over the v1 default on main and **58,213 (3.82%)** over the previous branch's shortest encoder. The same-weight v3 recipe improved 14 of 16 languages against v1. The optional 3× Japanese/Chinese recipe improved all 16 against v1 at each size, with slightly worse overall compression than standard v3.

[All 114 group and size rows](NIVO_TOKENIZER_V3.csv) · [Usage and checkpoint formats](NIVO_TOKENIZER.md)

## Decision

The comparison used 9,905,467 training characters and 3,556,084 held-out characters. For each size require fewer total tokens across all 38 groups and a lower mean cost across 16 languages. For that mean, pool a language's interface strings and FLORES prose, compute tokens per 1,000 Unicode code points, and average the 16 values equally. Require full vocabularies, lossless decoding, ordinary IDs only for untrusted input, and unchanged reference IDs. Only the four primary columns enter the default decision. Each run uses identical per-file weights.

V1 and original v2 use the frozen boundaries of main at `dee4f30`. V2 shortest uses the tagged Unicode splitter from `b35a75a` and minimum-token segmentation. V3 keeps that segmentation, attaches the final ASCII space to a word, extends letters with all Unicode marks and join controls, and groups ASCII punctuation runs, including an optional leading space. The 256-code-point piece bound remains. No normalization is applied by the tokenizer.

### All groups, raw token count

| Vocabulary | v1 | v2 | v2 shortest | v3 | Saved vs v1 | Saved vs v2 shortest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,465,165 | 2,449,053 | 1,914,857 | 1,871,040 | 24.10% | 2.29% |
| 16,384 | 2,307,831 | 2,285,509 | 1,693,511 | 1,641,378 | 28.88% | 3.08% |
| 32,768 | 2,194,904 | 2,161,993 | 1,524,764 | 1,466,551 | 33.18% | 3.82% |

### Mean language cost in tokens per 1,000 characters

| Vocabulary | v1 | v2 | v2 shortest | v3 |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 777.05 | 755.98 | 584.44 | 581.31 |
| 16,384 | 730.52 | 703.88 | 511.95 | 508.44 |
| 32,768 | 695.48 | 664.54 | 455.70 | 451.32 |

The four primary runs restored all 456 group encodings exactly. The two supplementary fits also restored all 228. For each old profile and size I separately ran the frozen trainer and encoder from the corresponding Git revision. All nine compact vocabulary SHA-256 digests and all nine held-out ID stream digests agreed. I also ran the frozen tagged ranked v2 encoder and the current reader on the same three merge tables. Their IDs agreed across 114 additional group and size combinations. Each vocabulary size uses the prefix of a deterministic 32,768-entry merge history. Earlier greedy choices are independent of the remaining budget. The 8,192-entry pilot trained its vocabulary independently and matched the prefix exactly.

### Raw counts for each language

These are interface strings plus aligned prose. Conversations, papers and code are shown separately so English receives no additional weight in the mean.

#### 8,192 entries

| Group | Characters | v1 | v2 | v2 shortest | v3 | v3 with 3× JA/ZH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 202,260 | 98,658 | 99,876 | 78,067 | 77,284 | 79,726 |
| Hindi | 161,185 | 141,457 | 100,328 | 79,516 | 79,317 | 82,283 |
| Marathi | 178,350 | 156,732 | 101,225 | 87,572 | 87,203 | 90,464 |
| Bengali | 154,239 | 139,947 | 141,855 | 84,551 | 83,872 | 86,915 |
| Tamil | 194,000 | 171,886 | 175,052 | 89,884 | 89,331 | 92,869 |
| Malayalam | 176,520 | 165,873 | 170,130 | 97,652 | 97,432 | 99,977 |
| Gujarati | 161,231 | 141,658 | 146,987 | 86,471 | 85,697 | 89,446 |
| Telugu | 154,799 | 138,939 | 144,293 | 84,770 | 84,193 | 87,090 |
| Arabic | 145,130 | 93,928 | 95,104 | 80,937 | 80,514 | 83,353 |
| Japanese | 93,782 | 80,955 | 82,913 | 86,289 | 85,785 | 75,870 |
| Simplified Chinese | 72,335 | 76,376 | 78,612 | 82,239 | 82,002 | 72,361 |
| Korean | 98,113 | 90,957 | 92,427 | 84,118 | 83,480 | 86,583 |
| Russian | 221,969 | 133,567 | 135,530 | 123,811 | 123,596 | 128,020 |
| German | 240,492 | 124,828 | 126,910 | 106,886 | 106,512 | 109,144 |
| Spanish | 244,470 | 130,467 | 131,970 | 104,467 | 103,844 | 106,978 |
| French | 243,523 | 129,446 | 130,496 | 104,821 | 104,158 | 106,824 |
| python | 90,032 | 33,046 | 37,491 | 35,955 | 32,537 | 33,415 |
| web | 23,573 | 9,301 | 10,858 | 10,589 | 8,889 | 9,091 |
| papers | 422,344 | 229,836 | 265,473 | 245,097 | 214,840 | 219,025 |
| chat_en | 203,209 | 99,616 | 101,495 | 77,497 | 76,997 | 79,339 |
| chat_ja | 3,985 | 3,881 | 3,942 | 4,079 | 4,068 | 3,671 |
| chat_zh | 70,543 | 73,811 | 76,086 | 79,589 | 79,489 | 70,603 |

#### 16,384 entries

| Group | Characters | v1 | v2 | v2 shortest | v3 | v3 with 3× JA/ZH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 202,260 | 90,564 | 91,642 | 68,780 | 67,941 | 69,412 |
| Hindi | 161,185 | 138,750 | 92,254 | 70,048 | 69,829 | 72,104 |
| Marathi | 178,350 | 153,568 | 90,541 | 76,003 | 75,358 | 77,729 |
| Bengali | 154,239 | 136,859 | 138,970 | 74,124 | 73,271 | 75,425 |
| Tamil | 194,000 | 168,782 | 171,956 | 78,261 | 77,881 | 80,248 |
| Malayalam | 176,520 | 161,355 | 166,425 | 85,489 | 85,392 | 87,888 |
| Gujarati | 161,231 | 138,051 | 143,816 | 75,513 | 74,823 | 76,740 |
| Telugu | 154,799 | 135,897 | 141,299 | 73,591 | 72,783 | 75,140 |
| Arabic | 145,130 | 85,916 | 87,169 | 71,317 | 70,850 | 72,478 |
| Japanese | 93,782 | 71,111 | 72,677 | 75,587 | 75,076 | 68,169 |
| Simplified Chinese | 72,335 | 67,621 | 68,925 | 71,676 | 71,332 | 65,235 |
| Korean | 98,113 | 83,525 | 84,860 | 74,662 | 73,885 | 75,770 |
| Russian | 221,969 | 117,939 | 119,617 | 104,936 | 104,252 | 108,348 |
| German | 240,492 | 112,255 | 113,710 | 94,087 | 93,652 | 95,813 |
| Spanish | 244,470 | 119,553 | 120,886 | 93,127 | 92,705 | 95,134 |
| French | 243,523 | 119,249 | 120,414 | 93,564 | 93,185 | 95,531 |
| python | 90,032 | 29,724 | 34,647 | 32,299 | 28,692 | 29,412 |
| web | 23,573 | 8,563 | 10,218 | 9,718 | 7,851 | 7,988 |
| papers | 422,344 | 208,361 | 251,831 | 229,631 | 192,479 | 197,227 |
| chat_en | 203,209 | 92,155 | 93,947 | 68,115 | 67,489 | 69,140 |
| chat_ja | 3,985 | 3,449 | 3,518 | 3,643 | 3,626 | 3,351 |
| chat_zh | 70,543 | 64,584 | 66,187 | 69,340 | 69,026 | 63,131 |

#### 32,768 entries

| Group | Characters | v1 | v2 | v2 shortest | v3 | v3 with 3× JA/ZH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 202,260 | 84,649 | 85,399 | 62,095 | 61,026 | 62,117 |
| Hindi | 161,185 | 136,720 | 86,275 | 63,269 | 62,809 | 64,202 |
| Marathi | 178,350 | 151,934 | 82,418 | 66,142 | 65,197 | 67,239 |
| Bengali | 154,239 | 134,311 | 136,819 | 65,479 | 64,552 | 66,191 |
| Tamil | 194,000 | 166,899 | 170,223 | 68,338 | 67,425 | 69,603 |
| Malayalam | 176,520 | 158,983 | 163,978 | 76,427 | 76,058 | 77,719 |
| Gujarati | 161,231 | 136,197 | 142,147 | 66,863 | 66,139 | 67,964 |
| Telugu | 154,799 | 134,048 | 139,446 | 64,241 | 63,385 | 65,699 |
| Arabic | 145,130 | 79,472 | 80,055 | 63,574 | 63,170 | 64,826 |
| Japanese | 93,782 | 63,605 | 65,088 | 68,041 | 67,356 | 62,207 |
| Simplified Chinese | 72,335 | 60,493 | 62,174 | 64,718 | 64,484 | 59,339 |
| Korean | 98,113 | 77,513 | 79,062 | 66,794 | 66,019 | 67,195 |
| Russian | 221,969 | 106,117 | 106,853 | 90,998 | 90,168 | 93,098 |
| German | 240,492 | 102,528 | 103,290 | 83,273 | 82,423 | 84,106 |
| Spanish | 244,470 | 110,968 | 111,721 | 82,925 | 82,297 | 84,193 |
| French | 243,523 | 111,099 | 111,611 | 84,485 | 83,792 | 85,525 |
| python | 90,032 | 27,835 | 33,082 | 30,060 | 26,197 | 26,664 |
| web | 23,573 | 8,170 | 9,862 | 9,151 | 7,208 | 7,306 |
| papers | 422,344 | 195,561 | 241,504 | 220,670 | 180,734 | 182,519 |
| chat_en | 203,209 | 86,582 | 87,958 | 61,519 | 60,637 | 61,730 |
| chat_ja | 3,985 | 3,092 | 3,138 | 3,318 | 3,298 | 3,053 |
| chat_zh | 70,543 | 58,128 | 59,890 | 62,384 | 62,177 | 57,678 |

### Protecting Japanese and Chinese

The paired v3 run increased Japanese and Chinese token counts relative to main. It also cost slightly more on these two languages' prose than v2 shortest. In follow-up runs only the training weights on Japanese and Chinese changed. A multiplier of 2 recovered part of the loss. The 3× recipe reduced all six Japanese/Chinese groups below v1 at 32k, while adding 13,622 tokens overall relative to standard v3. Its totals were 1,893,047, 1,661,413 and 1,480,173. This remains a separate manifest. Choose it for broader script coverage.

I then used a second split, the 997 previously unused FLORES-101 `dev` sentences per language. All 36 encodings decoded exactly. Each language's file was checked for exact line collisions against the corresponding training and `devtest` file. These rows are outside the default decision.

| Language | Vocabulary | Characters | v1 | v2 | v2 shortest | v3 | 2× | 3× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ja | 8,192 | 55,655 | 55,565 | 56,437 | 58,429 | 58,545 | 54,779 | 52,528 |
| zh_CN | 8,192 | 43,181 | 53,060 | 54,230 | 56,508 | 56,571 | 52,191 | 50,001 |
| ja | 16,384 | 55,655 | 49,636 | 50,135 | 52,018 | 52,142 | 49,572 | 47,912 |
| zh_CN | 16,384 | 43,181 | 46,855 | 47,218 | 49,340 | 49,413 | 46,398 | 44,985 |
| ja | 32,768 | 55,655 | 44,512 | 45,003 | 47,467 | 47,472 | 44,934 | 43,813 |
| zh_CN | 32,768 | 43,181 | 41,859 | 42,471 | 44,416 | 44,517 | 42,240 | 40,984 |

## Data and limits

The preparation script reads local files only. Its raw outputs and the learned vocabularies stay outside Git. Match source licenses and verify rights before redistributing any training material.

- Trusted Debian translations from Inkscape 1.4-6 and GIMP 3.0.4-3+deb13u11 (GPL), GTK 3.24.49-3 and GLib 2.84.4-3~deb13u5 (LGPL, see package notices). English uses source messages. Split by normalized source key. A translation can repeat in many contexts, so exact normalized target duplicates are filtered.
- Python and web code from this repository at `b35a75a7e18796c41303c2e5ed2ac41447bb6380`, held out by whole module. Code fragments can repeat between files.
- Local engineering shard `00000_arxiv-papers.jsonl.gz`, SHA-256 `af8b5379a50dfe77974d03218c586311b5fcb46e841ca821cf7e15662437c73b`. Only metadata marked CC0 was eligible. The split contains 24 training and 8 test papers, grouped by arXiv ID.
- [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b), Apache 2.0, `2023-04-12_oasst_ready.trees.jsonl.gz`, SHA-256 `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`. Four-turn paths split by normalized opening prompt. English supplies 400 training and 100 test dialogues. All 22 Japanese and 100 Chinese paths were held out.
- [FLORES-101](https://github.com/facebookresearch/flores), CC BY-SA 4.0, [archive](https://dl.fbaipublicfiles.com/flores101/dataset/flores101_dataset.tar.gz), SHA-256 `49fa80207b09fcc0eca8253ed13303b3a0ae0f16081af862601c73ac76f2cba6`. All 1,012 `devtest` lines for each language were reserved for evaluation.

Training targets roughly one million weighted characters per group, rounded to a positive whole-file multiplier. The 19,398,742 weighted characters include repetitions. All evaluation groups are counted once. Whole-entry filtering cannot exclude every shared phrase, paraphrase or translation. Interface strings dominate the multilingual training data. These results do not measure broad language understanding.

| Training group | Characters | Weight |
| --- | ---: | ---: |
| en | 620,707 | 2 |
| hi | 251,755 | 4 |
| mr | 391,217 | 3 |
| bn | 211,003 | 5 |
| ta | 331,591 | 3 |
| ml | 228,810 | 4 |
| gu | 280,174 | 4 |
| te | 192,207 | 5 |
| ar | 236,591 | 4 |
| ja | 310,967 | 3 |
| zh_CN | 251,772 | 4 |
| ko | 274,966 | 4 |
| ru | 707,386 | 1 |
| de | 767,042 | 1 |
| es | 774,684 | 1 |
| fr | 763,962 | 1 |
| python | 1,137,308 | 1 |
| web | 309,987 | 3 |
| papers | 1,032,312 | 1 |
| chat_en | 831,026 | 1 |

## Reproduction

Use Python 3.12.14 (Unicode 15.0), a checkout containing the pinned source revision, and fresh output directories outside Git. The comparison writes vocabulary states and reports including encoding seconds per size, fit seconds, hashes and counts. Each 32k fit took approximately 40–50 seconds in overlapping CPU runs. Those times include machine contention.

```bash
python -m scripts.prepare_tokenizer_v3 "$DATA" --flores "$FLORES" --papers "$PAPERS" --chats "$CHATS"
for profile in v1 v2 v2-shortest v3; do
  python -m scripts.compare_tokenizer_v3 "$DATA/manifest.json" "$RUNS/$profile" "$profile"
done
for profile in han han3; do
  python -m scripts.compare_tokenizer_v3 "$DATA/$profile.json" "$RUNS/$profile" v3
done
python -m scripts.check_tokenizer_v3 "$RUNS" --han > "$RUNS/counts.csv"
diff -u docs/NIVO_TOKENIZER_V3.csv "$RUNS/counts.csv"
```

For the second split, load each `SIZE.vocab` JSON using `ByteBPETokenizer.from_state`, then encode each UTF-8 archive member `flores101_dataset/dev/{jpn,zho_simpl}.dev` as one string, retaining all newlines.

- Training SHA-256 `afdb92f6e1d0705644a782a02f22f41ee9aa5f4324b01f3e6b4e064362b4e662`
- Heldout SHA-256 `7300d2e61e5b6b0777cd37401d71b50ce27143abade5b8af7ae898dc132af2ec`

## Fresh chat model pilot

After the tokenizer gate, a fresh three-layer Nivo Transformer trained on CPU for 800 steps with the equal-character 8k v3 vocabulary, 96 embedding dimensions, four heads, seed 42 and 1,091,232 parameters. Only the 921 authored chat pilot examples trained model weights. The larger corpus trained the vocabulary. The pilot saw 143,089 supervised targets. PyTorch 2.15.0+cpu, one thread, batch size 16. The full command including fitting, training and initial scoring took 193 seconds.

```bash
python -m medha_local_llm.nivo_pilot --out "$PILOT" --vocab-size 8192 --tokenizer-corpus "$DATA/manifest.json" --steps 800
python -m medha_local_llm.nivo_pilot --replay "$PILOT/nivo-v3.pt"
python -m medha_local_llm.nivo_pilot --replay "$PILOT/nivo-v3.pt" --transfer
```

Final-turn cross entropy on the development set dropped from 9.0258 to 0.1843. Exact replies rose from 0/225 at initialization to 172/225 after reload. Greedy generation from prompts alone reproduced that count including the end token. On separate wording probes it scored 121/142. These are narrow template tasks. Earlier pilots used the first 225 prompts during development and published results for the 142 additional prompts. Both sets are separate from the 921 training examples. Treat these as regression tests. The split tests new values or wording within familiar task types. For comparison, the archived [v2 pilot](NIVO_CHAT_PILOT.md) with SHA-256 `b000458c9b50654c6498803901c43af0ebf64a2a6a37cd2ccdbbb79e7b6ccb7c` replayed under this loader at exactly its published 145/225 and 57/142. Model size, training schedule and vocabulary changed together, so the difference cannot be attributed to tokenization alone.

| Probe | Exact replies | Prompts |
| --- | ---: | ---: |
| replay / starter_rephrased | 6 | 9 |
| replay / python | 6 | 6 |
| replay / python_rephrased | 6 | 6 |
| replay / equation | 68 | 68 |
| replay / equation_rephrased | 18 | 68 |
| replay / recall_en | 34 | 34 |
| replay / recall_hi | 34 | 34 |
| transfer / python | 2 | 6 |
| transfer / equation | 51 | 68 |
| transfer / recall_en | 34 | 34 |
| transfer / recall_hi | 34 | 34 |

The largest remaining failures were equation rewording (18/68) and Python transfer (2/6). Production weights were left untouched. Checkpoint SHA-256 `edeffd1485eb49094ab60eecd791c36b3504ceffdbe245c754d65f2b19e2f81a`. The paired 8k vocabulary SHA-256 is `6047366301154a6c6b8dc7bcd9197071a5c11c42089261647129af3ff53a593d`.
