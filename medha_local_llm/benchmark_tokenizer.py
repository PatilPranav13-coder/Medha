"""Compare native BPE vocabularies on identical, held-out text without inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import string
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from itertools import product
from pathlib import Path

from medha_local_llm.prepare_1b import prepare
from medha_local_llm.tokenizer import (
    BYTE_VOCAB_SIZE, MAX_VOCAB_SIZE, ByteBPETokenizer, learn_bpe, pretokenize, special_tokens,
)

# Original diagnostics, never included in fitting. The small fixture exercises
# code paths and vocabulary limits. Use representative approved shards for tuning.
PROBES = {
    "python": "def normalize(samples):\n    mean = sum(samples) / len(samples)\n    return [x - mean for x in samples]\n",
    "typescript": "export const scale = (xs: number[], k = 2) => xs.map(x => x * k);\n",
    "math": "For f(x) = x³ − 2x, f′(x) = 3x² − 2. Integrate ∫₀¹ x dx = 0.5 and compare Δp ≤ 3.14159×10⁻⁶ Pa.\n",
    "science": "A thin film conducts heat along the substrate. Report the measured gradient, uncertainty and units.\n",
    "hindi": "प्रयोग में तापमान और दाब के मान अलग-अलग लिखें। परिणाम की अनिश्चितता कितनी है?\n",
    "mixed": "معدل التدفق ١٢٫٥  |  सतत जाँच  |  誤差範囲  |  café 🧪  |  <tool_call> <think> <cite>\r\n",
}


def _fixture(size: int) -> ByteBPETokenizer:
    sample = (
        "def scale(x, y):\n    return x * y\nconst average = (x, y) => (x + y) / 2;\n"
        "Energy and temperature changes in the measured sample. Heat capacity in J/(kg K).\n"
        "The sensor uncertainty is ±0.01 K. ∫ f(x) dx, a² + b² = c², ΔE = 3.14×10⁻⁴ J.\n"
        "दाब और तापमान में होने वाले परिवर्तन को मापें। गणना के बाद इकाई जाँचें।\n"
        "試験結果を記録します。 تجربة  🔬\n"
    )
    pieces = Counter(pretokenize(sample * 12, version=2))
    # 52³ possible compiler-style identifiers exercise genuine high merge IDs
    # without downloading a corpus or implying representative training quality.
    for i, chars in enumerate(product(string.ascii_letters, repeat=3)):
        if i == size:
            break
        pieces["".join(chars)] += 2
    return learn_bpe(pieces, size, version=2)


def fit(size: int, inputs: list[Path], sample_bytes: int) -> ByteBPETokenizer:
    if not inputs:
        return _fixture(size)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        sealed = root / "sealed.jsonl"
        # Reuse the preparer's split checks, including every supplied test row.
        with sealed.open("w", encoding="utf-8") as output:
            for name, text in PROBES.items():
                row = {
                    "schema_version": "1.0.0", "dataset_split": "test",
                    "record_id": f"medha-bpe-probe-{name}", "text": text,
                    "provenance": {"source_dataset": "medha-bpe-probes", "underlying_license": "held-out"},
                }
                output.write(json.dumps(row) + "\n")
        prepare([sealed, *inputs], root / "tokens", size, sample_bytes, tokenizer_version=2)
        return ByteBPETokenizer.from_state(json.loads((root / "tokens/tokenizer.json").read_bytes()))


def _speed(encode: Callable[[str], list[int]], text: str, expected: list[int], repeats: int) -> float:
    if encode(text) != expected:
        raise ValueError("Encoder returned different token IDs during warmup.")
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        ids = encode(text)
        timings.append(time.perf_counter() - start)
        if ids != expected:
            raise ValueError("Encoder returned inconsistent token IDs.")
    return round(len(text.encode("utf-8")) / statistics.median(timings))


def measure(tokenizer: ByteBPETokenizer, *, repeats: int, rust: bool) -> dict:
    state = json.dumps(tokenizer.state(), separators=(",", ":")).encode()
    report = {
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": hashlib.sha256(state).hexdigest(),
        "tokenizer_json_bytes": len(state),
        "domains": {},
    }
    accelerated = None
    if rust:
        from medha_local_llm.rust_bpe_benchmark import RustBPE
        accelerated = RustBPE(tokenizer)
    control_ids = set(tokenizer.special_token_ids.values())
    for name, sample in PROBES.items():
        size = len(sample.encode("utf-8"))
        ids = tokenizer.encode(sample)
        if control_ids.intersection(ids) or tokenizer.decode(ids) != sample:
            raise ValueError(f"Failed UTF-8 round trip or control-token isolation in {name}.")
        if accelerated and accelerated.encode(sample) != ids:
            raise ValueError(f"Rust BPE disagrees with native token IDs in {name}.")
        # Benchmark larger buffers to reduce the impact of timer precision.
        text = sample * max(1, 4096 // size)
        expected = tokenizer.encode(text)
        metrics = {
            "utf8_bytes": size, "tokens": len(ids), "bytes_per_token": round(size / len(ids), 4),
            "round_trip": True, "native_bytes_per_second": _speed(tokenizer.encode, text, expected, repeats),
        }
        if accelerated:
            metrics["rust_bytes_per_second"] = _speed(accelerated.encode, text, expected, repeats)
            metrics["rust_ids_match"] = True
        report["domains"][name] = metrics
    return report


def benchmark(sizes: list[int], inputs: list[Path], sample_bytes: int, repeats: int, rust: bool) -> dict:
    minimum = BYTE_VOCAB_SIZE + len(special_tokens(2))
    if not sizes or any(type(n) is not int or not minimum <= n <= MAX_VOCAB_SIZE for n in sizes):
        raise ValueError(f"Choose vocabulary sizes between {minimum} and {MAX_VOCAB_SIZE}.")
    if repeats < 1 or sample_bytes < 1 or len(set(sizes)) != len(sizes):
        raise ValueError("Sizes must be distinct and repetition and sampling limits positive.")
    start = time.perf_counter()
    largest = fit(max(sizes), inputs, sample_bytes)
    fit_seconds = time.perf_counter() - start
    if largest.vocab_size != max(sizes):
        raise ValueError("Insufficient merges to represent the requested size.")
    # Smaller vocabularies are deterministic prefixes of the same BPE run.
    # Each tokenizer reconstructs its own control IDs after the final merge.
    results = []
    for size in sorted(sizes):
        tokenizer = largest if size == max(sizes) else ByteBPETokenizer(largest.merges[:size - minimum], version=2)
        results.append(measure(tokenizer, repeats=repeats, rust=rust))
        del tokenizer
    return {
        "format": "medha-tokenizer-benchmark-v1", "python": platform.python_version(),
        "platform": platform.system(), "architecture": platform.machine(),
        "training": "approved_shards" if inputs else "synthetic_identifier_stress",
        "sample_limit_bytes": sample_bytes if inputs else None,
        "fit_seconds": round(fit_seconds, 4), "repeats": repeats, "results": results,
        "probe_sha256": hashlib.sha256(json.dumps(PROBES, sort_keys=True).encode()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", action="store_true", help="Synthetic diagnostics only")
    group.add_argument("--input", type=Path, action="append", help="Approved JSONL, repeat for each shard")
    parser.add_argument("--sizes", nargs="+", type=int, default=[32768, 65536, 131072])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sample-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--rust", action="store_true", help="Require the pinned comparison tool and identical IDs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output file.")
    report = benchmark(args.sizes, args.input or [], args.sample_bytes, args.repeats, args.rust)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Measured {len(report['results'])} vocabularies on {len(PROBES)} domains. Wrote {args.out}.")


if __name__ == "__main__":
    main()
