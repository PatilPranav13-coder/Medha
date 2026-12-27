"""Reproducible CPU diagnostics for encoding and prompt sizing without a model."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
import tracemalloc

from medha_local_llm.tokenizer import ByteBPETokenizer

SAMPLE = (
    "def solve_heat(x_1, y_2):\n    return x_1 ** 2 + y_2\r\n"
    "दाब और तापमान से ऊर्जा ⚙️ Δx=2.45×10⁻⁶Pa café\n"
)


def measure(version: int) -> dict:
    rng = random.Random(139)

    def word(length: int) -> str:
        return "".join(rng.choices("abcdefghij", k=length))

    corpus = (SAMPLE * 3 + " ".join(word(75) for _ in range(100))) * 2
    tok = ByteBPETokenizer.train(corpus, vocab_size=518, version=version)
    fixtures = {
        "mixed": SAMPLE * 240,
        "identifiers": " ".join(word(213) for _ in range(96)),
        "repeated": ("ab" * 128 + " ") * 60,
    }
    results = {}
    for name, text in fixtures.items():
        expected = tok.encode(text)
        if tok.decode(expected) != text:
            raise ValueError("Tokenizer round trip failed.")
        timings = []
        for _ in range(7):
            start = time.perf_counter_ns()
            ids = tok.encode(text)
            timings.append(time.perf_counter_ns() - start)
            if ids != expected:
                raise ValueError("Inconsistent token IDs.")
        results[name] = {
            "bytes": len(text.encode()), "tokens": len(expected),
            "id_sha256": hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
            "median_ms": round(statistics.median(timings) / 1e6, 3),
        }

    # Use the exact same script against the earlier tokenizer revision.
    prompt = SAMPLE * 5000
    count = getattr(tok, "count_tokens", lambda text: len(tok.encode(text)))
    tracemalloc.start()
    try:
        token_count = count(prompt)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if token_count != len(tok.encode(prompt)):
        raise ValueError("Inconsistent prompt budget.")
    results["count"] = {"bytes": len(prompt.encode()), "tokens": token_count, "peak_bytes": peak}
    return results


if __name__ == "__main__":
    print(json.dumps({version: measure(version) for version in (1, 2, 3)}, indent=2))
