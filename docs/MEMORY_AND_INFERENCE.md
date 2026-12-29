# Nivaru memory and inference efficiency

This document describes the first production-code slice for hierarchical memory and native KV-cache efficiency. It does not claim that every research technique in the roadmap is implemented.

## Hierarchical memory in the workspace API

The workspace keeps user-controlled records in the existing `memories` table. Each has a kind (semantic note, episode, preference, decision, project fact or technical reference), importance from 1 to 5, confidence, source and optional expiry. User-supplied source and confidence describe a note. They do not verify a claim.

The signed-in workspace lists the current project's memories and global memories. Editing a global memory while a project is open keeps it global. The editor shows the scope before saving. Expiry times are entered in local time and normalized to UTC. Expiry excludes the record from retrieval. Listing and deletion remain available.

| Endpoint | Behavior |
| --- | --- |
| `GET /api/memories` | List the signed-in user's records. |
| `POST /api/memories` | Create a personal or owned project memory. |
| `PATCH /api/memories/{memory_id}` | Submit the complete editable record including the original project ID. The API rejects scope changes, records a user correction and discards any stale embedding. |
| `DELETE /api/memories/{memory_id}` | Remove an owned record. |

### Retrieval policy

1. Filter by owner, current project and expiry. Project chats also allow global memories. App Developer planning uses only the selected project's records.
2. Load up to 300 candidates ordered by importance and recency. Resolve differing values with the same normalized kind and label for decisions, preferences, project facts, technical references and explicitly keyed facts. Prefer the project value, then the newest value. Generic labels, episodes and ordinary notes can coexist. This detects competing values, not logical contradictions expressed under different names.
3. Rank by lexical overlap, phrase matches, optional matching-model cosine similarity, importance and confidence. Chat considers six records. Standing preferences and project decisions or facts can fill spare slots. The original workspace saved project preferences as generic notes. Chat still admits these notes within the same project. The App Developer planner requires a match for generic notes. Unrelated technical references are excluded. The agent's pinned-memory API retains its original fallback behavior.
4. Keep the current question intact. Reserve output space. Preserve numbered evidence as complete records. Compress long memory values around matching lines or sentences before wrapping them as untrusted data. Excerpts may omit important qualifications. The chat memory allowance is `MEDHA_MEMORY_CONTEXT_TOKENS` (default 384). Profile notes and Intelligence project history each have an independent ceiling of one third of the remaining space, capped at 1,024 units each. Zero memory allowance disables saved-memory injection and episodic recall. The final fitter admits only complete wrapped blocks. Remote budgets use conservative byte estimates.

### Current limits

- Chat captures only explicit leading “remember” instructions, using a key derived from the preference domain, project or fact subject. Sensitive patterns are rejected. [Private memory commands](INTELLIGENCE.md#private-memory-commands) skip public search, inference and contribution review. A correction invalidates previous embeddings before optional reindexing of the committed value.
- Setting `MEDHA_MEMORY_SEMANTIC_ENABLED=true` with a configured embedding model permits sending explicit chat memories and the current query to the configured embedding endpoint. This is off by default. Manual edits use keyword retrieval. Document indexing retains its separate opt-in. Preview remains local.
- INT-02 uses the existing task JSON field. There is no additional migration. See [project continuity](INTELLIGENCE.md#int-02-project-continuity) for episode selection, source checks and limits.

## Native Transformer KV cache

The from-scratch model already includes a decoder-only Transformer with GQA, RoPE, RMSNorm and SwiGLU. This change preserves checkpoint tensor shapes and adds:

- A PyTorch SDPA `enable_gqa` path to avoid explicitly expanding K/V heads when the installed PyTorch version supports it.
- A compatibility fallback that repeats K/V heads for older PyTorch versions.
- Optional FP16 or BF16 retained KV storage during generation. The model weights and projection computation retain their normal dtype; stored K/V tensors are converted back to the model dtype before the next decode step.
- A helper to measure allocated KV tensor bytes.

Configure native cache storage with:
- `MEDHA_NATIVE_KV_CACHE_DTYPE=none` (default, no precision change)
- `MEDHA_NATIVE_KV_CACHE_DTYPE=fp16`
- `MEDHA_NATIVE_KV_CACHE_DTYPE=bf16`

A lower-precision cache reduces the bytes used by retained tensors, but it can introduce numerical differences and conversion overhead. Validate it on the target device and task benchmark before enabling it in production. Default-precision generation now preallocates one KV buffer per layer at the configured context-window capacity and writes decode rows in place, avoiding repeated full-history `torch.cat` copies. The native serving adapter also keeps an LRU cache of the first system-message prefix K/V state, keyed by checkpoint hash, exact prefix tokens and device. It is capped at four entries and 64 MiB, and is used only in default-precision mode. This avoids recomputing an identical system prefix across requests while preventing user/project conversation turns from entering the shared cache. It is a static per-request cache plus a bounded immutable system-prefix cache, not a paged multi-request allocator. Reduced-precision cache mode remains on the dynamic compatibility path because the current attention kernels cast retained K/V to the model compute dtype. Block-paged allocation, CPU/GPU offloading, cache eviction for active sequences and speculative decoding remain follow-ups.

## Validation requirements

For every inference optimization, compare against an uncompressed full-cache baseline on identical prompts and checkpoints. Record:
- Output/task quality and long-context retrieval accuracy.
- Cache allocation in bytes and peak GPU memory.
- Prefill throughput, time to first token and decode tokens/second.
- p50/p95 latency and concurrency.
- Device, PyTorch version, model/checkpoint hash and cache dtype.

A smaller cache alone is not a successful optimization if answer quality or total latency regresses beyond the product's acceptance threshold.


## Benchmarking native KV modes

Use the checked-in benchmark on the same checkpoint, device and prompt for every mode:

```bash
python -m medha_local_llm.bench_inference --checkpoint ./checkpoint.pt --device cuda --new-tokens 128 --warmup 2 --repeats 10
```

It reports p50/p95 end-to-end generation latency, generated tokens/second, an analytical K/V allocation estimate and peak CUDA allocation. The default `none` path preallocates to the model context window; FP16/BF16 currently use the dynamic compatibility path. This is a local measurement harness, not a claim of performance improvement. Include the checkpoint hash and hardware/PyTorch versions when comparing results.
## Cached decoding parity

Generation copies both keys and values into the static buffers after prefill. The model test compares next-token logits at each decoding step with and without a reused system prefix. The unified checkpoint path keeps its expert-specific prompt framing and greedy science-planner settings.
