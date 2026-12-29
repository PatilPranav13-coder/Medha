#!/usr/bin/env python3
"""Extract approved book PDFs into page-aware Medha pretraining JSONL."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha_local_llm.book_corpus import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
