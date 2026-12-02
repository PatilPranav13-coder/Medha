"""Check equations in the actual train/validation token bytes of an extracted science release."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch

from datasets.multidisciplinary_papers.equations import CLOSE, OPEN, SPANS, relation_count
from medha_local_llm.sharded_data import load_sharded_dataset
from medha_local_llm.tokenizer import ByteBPETokenizer


def decoded_documents(stream: torch.Tensor, tokenizer: ByteBPETokenizer) -> Iterator[str]:
    pending: list[int] | None = None
    for chunk in stream.split(65536):
        for token in chunk.tolist():
            if token == tokenizer.bos_token_id:
                if pending is not None:
                    raise ValueError("Nested document boundary in the native stream")
                pending = []
            elif token == tokenizer.eos_token_id:
                if pending is None:
                    raise ValueError("Unmatched end of document")
                yield tokenizer.decode(pending)
                pending = None
            elif pending is None:
                raise ValueError("Content outside a native document")
            else:
                pending.append(token)
    if pending is not None:
        raise ValueError("Truncated native document")


def measure(documents: Iterable[str]) -> dict:
    spans = relations = count = 0
    digest = hashlib.sha256()
    for text in documents:
        count += 1
        matches = SPANS.findall(text)
        if text.count(OPEN) != len(matches) or text.count(CLOSE) != len(matches) or any(OPEN in m for m in matches):
            raise ValueError("An equation crosses a document boundary or is malformed")
        for item in matches:
            raw = item.encode()
            digest.update(len(raw).to_bytes(4,"big"))
            digest.update(raw)
        spans += len(matches)
        relations += relation_count(text)
    return {"documents": count, "math_spans": spans, "relations": relations, "ordered_math_sha256": digest.hexdigest()}


def verify(root: Path) -> dict:
    bundle = json.loads((root/"bundle.json").read_bytes())
    sources_path = root/"attribution/sources.json"
    if hashlib.sha256(sources_path.read_bytes()).hexdigest() != bundle["files_sha256"]["attribution/sources.json"]:
        raise ValueError("Source attribution digest differs from the bundle")
    expected = {"train": Counter(), "validation": Counter()}
    for row in json.loads(sources_path.read_bytes())["sources"]:
        if "equation_count" in row:
            expected[row["split"]].update(relations=row["equation_count"], math_spans=row["math_span_count"])
    if any(not part["relations"] for part in expected.values()):
        raise ValueError("Expected equation-bearing source records in both splits")
    tok, streams, fingerprint = load_sharded_dataset(root/"data", bundle["context"])
    if fingerprint != bundle["files_sha256"]["data/manifest.json"]:
        raise ValueError("Native manifest differs from the package fingerprint")
    result = {}
    for split, stream in streams.items():
        stats = measure(decoded_documents(stream,tok))
        if any(stats[key] != value for key,value in expected[split].items()) or stats["documents"] != bundle["documents"][split]:
            raise ValueError(f"Decoded {split} records differ from the source inventory")
        result[split] = dict(stats,tokens=stream.numel())
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path,help="Directory containing bundle.json, data and attribution")
    print(json.dumps(verify(parser.parse_args().root),sort_keys=True,indent=2))
