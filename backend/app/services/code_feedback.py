"""Report syntax errors in complete Python fences without executing code."""
from __future__ import annotations

import ast
import re

_FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_MAX_BLOCKS = 8
_MAX_SOURCE_CHARS = 12_000


def python_syntax_feedback(answer: str) -> str:
    opener = ""
    indent = block_number = 0
    source: list[str] = []
    size = 0
    check = False
    issues: list[str] = []
    for line in answer.splitlines():
        match = _FENCE.fullmatch(line)
        if not opener:
            if not match:
                continue
            padding, opener, label = match.groups()
            indent = len(padding)
            words = label.strip().split(maxsplit=1)
            check = bool(words and words[0].casefold() in {"python", "py"})
            if check:
                block_number += 1
                if block_number > _MAX_BLOCKS:
                    break
            source = []
            size = 0
        elif match and match[2][0] == opener[0] and len(match[2]) >= len(opener) and not match[3].strip():
            opener = ""
            if check and source:
                try:
                    ast.parse("\n".join(source))
                except SyntaxError as exc:
                    issues.append(f"block {block_number}, line {exc.lineno or 1}")
                except (ValueError, RecursionError):
                    # The checker is advisory. Limits in parsing cannot abort a reply.
                    continue
        elif check:
            size += len(line) + 1
            if size <= _MAX_SOURCE_CHARS:
                source.append(line[min(indent, len(line) - len(line.lstrip(" "))):])
            else:
                check = False
    if not issues:
        return ""
    return "\n\n> Python syntax error in " + ", ".join(issues) + ". This check only parses code."
