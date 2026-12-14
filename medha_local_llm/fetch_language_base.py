"""Explicit setup step, separate from offline inference, evaluation and training."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

from .qwen import BASE, FILES, REVISION


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        path = directory / name
        if path.exists():
            with path.open("rb") as existing:
                if path.stat().st_size == size and hashlib.file_digest(existing, "sha256").hexdigest() == digest:
                    continue
            raise ValueError("Unexpected existing base file. Choose a fresh directory.")
        url = f"https://huggingface.co/{BASE}/resolve/{REVISION}/{name}"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            partial = Path(tmp) / name
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("xb") as dest:
                remaining = size
                while chunk := source.read(1024 * 1024):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Unexpected download size.")
                    dest.write(chunk)
            with partial.open("rb") as stream:
                if remaining or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("Base download failed verification.")
            # Publish a verified file without overwriting a concurrent installation.
            path.hardlink_to(partial)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    fetch(parser.parse_args().out)
