# Nivo local studio

This experiment adds short coding and conversation skills, landscape illustrations and file exports to the local [Phase 1 model](NIVARU_PHASE1.md). It runs on CPU. The production service, paid infrastructure and 100M research preset are unchanged.

[Sample binary search PDF](examples/nivo-study.pdf) · [Editable Word notes](examples/nivo-notes.docx)

![Moonlit water between two headlands, generated locally from a request for the ocean at night](examples/nivo-night.png)

## Run locally

Use the pinned project environment from the repository root. Measurements used Python 3.12 and PyTorch 2.15.0 on CPU. No new runtime packages are required. Use only trusted checkpoints. The two unpublished GitHub drafts require repository access.

1. Download `nivaru-intelligence.pt` from the [Phase 1 draft](https://github.com/PatilPranav13-coder/Medha/releases/tag/untagged-85aa2be1bb017557e8c0).
2. Get `nivo-studio.pt` from the Nivo code, conversation and landscape generation draft in [Releases](https://github.com/PatilPranav13-coder/Medha/releases), or reproduce the training below. Keep the files outside Git. Each draft has a SHA256SUMS manifest.
3. Check the two files and start the development server on loopback.

```bash
export MEDHA_EXPERIMENTAL_CHECKPOINT=/path/to/nivaru-intelligence.pt
export NIVO_SKILLS_CHECKPOINT=/path/to/nivo-studio.pt
export OMP_NUM_THREADS=1
echo "77dedf531e63378e0f502e823b0d609c0c4bed23aabb533da0cc9288d306cc12  $MEDHA_EXPERIMENTAL_CHECKPOINT" | sha256sum -c -
echo "fe53a5c2f5045e07446e43d3f15190c54a61a9b1b04c00c2c7af1abf0b26dae5  $NIVO_SKILLS_CHECKPOINT" | sha256sum -c -
python -m uvicorn medha_local_llm.app:app --host 127.0.0.1 --port 49217 --no-access-log
```

Visit `http://127.0.0.1:49217/`. Unset `NIVO_SKILLS_CHECKPOINT` and restart to use the original model alone. This local experimental server has no production authentication or capacity management.

| Try asking | What to expect |
| --- | --- |
| Write a Python function to check whether a word is a palindrome. | A function and a downloadable source file |
| I have a job interview tomorrow. | A short reply. Follow up with “Tell me more.” |
| Draw the ocean at night. | An 800 × 500 PNG |
| Make a PDF guide about binary search. | A short explanation and example |
| Write a Word document about the water cycle. | Editable paragraphs |
| Export that as plain text. | The preceding text reply when included in the request history |

To supply your own text, start with `Create a PDF:` followed by the text. Other formats include Word, Markdown and plain text. PDFs use a built-in WinAnsi font. Choose Word or UTF-8 text for scripts the PDF font cannot represent.

### Local API

`POST /chat` keeps the existing `message` field and accepts up to four previous question/answer pairs in `history`. Only complete pairs fitting the base context are included, starting from the most recent. The current message is never truncated. The new short follow-ups use just the last pair. The browser keeps display history in memory until reset or reload. No conversation is saved to disk by this feature.

Replies have a `reply` string and an optional `file` with `filename`, `mime` and base64 `data`. Only PNG previews render inline. The browser treats all model text as text, never executes code and releases download URLs on reset. The model server does not accept output paths or run generated programs.

## What was trained

- Freeze the 100-layer parent and train two independent copies of its final Transformer blocks to predict a topic. The input includes a domain marker. Explicit request and vocabulary checks constrain the domain, and a confidence threshold of 0.93 allows abstention. The controller binds the output language, optional function name, file format and time of day separately.
- Train a conditional GRU to generate the answer one token at a time. It learned 24 reference functions and 30 conversation or lesson outputs. The runtime loads learned weights and vocabulary. The authored examples stay in the training and evaluation modules. The small decoder mainly reproduces these practiced answers.
- Train a coordinate network to predict six pixel layers for synthetic mountains, desert and ocean scenes. It saw 1,800 batches of 1,536 sampled points. Procedural compositing applies the palette, sun or moon, grain, stars and reflections. The model cannot render arbitrary subjects or photographs.
- Use deterministic, bounded in-memory writers for PDF, Word, Markdown and text. The learned model can supply the content for six study topics. Direct exports also accept text provided by the user.

The final run used seed 884 and 4,873 reader examples including prior training requests for abstention. It selected step 350 of 450. After removing four validation inputs identical to training inputs following normalization, 22 of 26 distinct validation prompts were accepted and correct. The writer reached 54/54 autoregressive training recall at step 250. All 1,096 parent tensors and the source file were unchanged. The add-on contains 471,582 parameters. The training and validation examples were authored or generated in this project. No external text or images were downloaded.

## Results and limits

The post-selection probes were written after choosing the checkpoint. They cover new requests for known functions, conversation topics and scenes. The comparison gives credit for exact expected answers, including formatting. A different valid solution can fail this check. It measures recall under changed wording and cannot assess open-ended assistance.

| Post-selection cases | Phase 1 alone | With studio |
| --- | ---: | ---: |
| Python and JavaScript requests | 0/12 | 10/12 |
| First conversational replies | 0/15 | 14/15 |
| Correct initial and follow-up replies | Unmeasured | 14/15 |
| Correct scene routed to PNG | No file output | 5/6 |

After stripping presentation words and unknown tokens, 11 code and 14 chat inputs differed from training and validation reader inputs. Of these, 9 and 13 respectively matched. The two missed code requests described keeping first occurrences and flattening nested arrays. The missed conversation was about a failed test. The ocean-at-noon request was declined. Two unsupported image prompts elicited scope clarifications. None of eight unrelated requests produced a file.

Separate development checks matched 22/24 code prompts, 14/15 two-turn conversations and 5/6 scene requests. All six generated PDF guides contained the expected explanation and example. All four supplied-text exports were readable. The numerical image decoder correctly assigned 23,789/24,000 layer labels at held-out composition offsets. The layer classification score measures pixel placement. Visual quality needs human review.

All 24 decoded programs matched reviewed reference source byte for byte when given the correct topic and language. The fixed reference programs passed 36 Python and 36 JavaScript input/output checks. The test harness runs only the repository's reviewed reference programs. Model output is never passed to an interpreter. The code covers a dozen short tasks. Function names can vary, but the implementation assumes valid argument types. Review before use.

The new path intercepted zero turns in the earlier 1,050-case paired set, 320 coding and equation cases, 360 Phase 1 probes, 63 reasoning cases and 2,281 earlier fixed-history cases. These groups overlap. This routing check uses reference history and does not rescore the full base model. No unrestricted retention claim follows. An alternative word-masking trial intercepted an earlier dialogue and a neutral control. We kept the more conservative model.

### Reproduce

Use a fresh output path. A retrained checkpoint may have a different digest on other systems. Run the reference program test only in a trusted checkout with Node available. The PDF audit uses the existing backend test dependencies.

```bash
parent="$MEDHA_EXPERIMENTAL_CHECKPOINT"
out=$(mktemp -d)
model="$out/nivo-studio.pt"
python -m medha_local_llm.train_studio "$parent" --out "$model" > "$out/training.json"
python -m scripts.audit_studio "$parent" "$model"
python -m scripts.audit_studio_transfer "$parent" "$model"
python -m scripts.check_studio_programs "$parent" "$model"
python -m scripts.audit_studio_retention "$parent" "$model"
python -m unittest medha_local_llm.tests.test_studio
```

The standard routing check runs 1,018 paired cases. For the additional 32 name probes, verify the supplemental `novel.py` from the Phase 1 draft, then pass `novel.probes()` as the second argument of `scripts.audit_studio_retention.retention`. The Nivo studio draft includes the measured JSON, source checkpoint digest, downloads and sample files. Treat the published prompts as development data in future experiments.
