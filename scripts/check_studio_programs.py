"""Verify decoding and exercise the reviewed reference programs on fixed inputs.

No model-generated text or user prompt is ever passed to an interpreter.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.studio_data import PROGRAMS
from medha_local_llm.studio_model import load_studio

# Each entry supplies positional arguments and an independently specified result.
FIXTURES = [
    [([[3, 1, 3, 2]], [3, 1, 2]), ([[]], []), ([["b", "b"]], ["b"])],
    [(["orbit"], "tibro"), ([""], ""), (["a🚀"], "🚀a")],
    [(["level"], True), (["race"], False), ([""], True)],
    [([54, 24], 6), ([0, 17], 17), ([-81, 27], 27)],
    [(["AEiou"], 5), (["rhythm"], 0), (["Train"], 2)],
    [([0], 1), ([1], 1), ([6], 720)],
    [([[1, 2, 3, 4]], 2.5), ([[]], None), ([[-2, 2]], 0)],
    [([[[1, 2], [], [3]]], [1, 2, 3]), ([[]], []), ([[[[2]]]], [[2]])],
    [([0], 0), ([1], 1), ([10], 55)],
    [([[-2, 3]], 13), ([[]], 0), ([[4, 5]], 41)],
    [([2], True), ([49], False), ([1], False)],
    [([[1, 4, 4, 8], 4], 1), ([[], 0], -1), ([[2, 8], 9], -1)],
]


def check(parent: Path, skills: Path) -> dict:
    base, _ = load_checkpoint(parent, "cpu")
    net = load_studio(skills, parent, base)
    scores = {}
    for variant, lang in enumerate(("python", "javascript")):
        for idx, (row, tests) in enumerate(zip(PROGRAMS, FIXTURES, strict=True), 1):
            source = row[1 + variant]
            if net.writer.decode(idx, variant) != source:
                raise ValueError(f"Unexpected decoding for {lang} task {idx}")
            name = re.match(r"(?:def|function) (\w+)\(", source)[1]
            args = [a for a, _ in tests]
            if variant == 0:
                script = source + f"\nimport json\nprint(json.dumps([{name}(*x) for x in {args!r}]))"
                command = [sys.executable, "-I", "-S", "-c", script]
            else:
                script = source + f"\nconsole.log(JSON.stringify({json.dumps(args)}.map(x => {name}(...x))));"
                command = [shutil.which("node") or "node", "--no-addons", "-e", script]
            result = subprocess.run(command, capture_output=True, check=True, timeout=4, env={})
            if json.loads(result.stdout) != [b for _, b in tests]:
                raise ValueError(f"Unexpected results for {lang} task {idx}")
        scores[lang] = dict(byte_identical=len(PROGRAMS), passed=sum(map(len, FIXTURES)))
    return dict(checkpoint=digest(skills), scores=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("studio", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.parent, args.studio), indent=2))
