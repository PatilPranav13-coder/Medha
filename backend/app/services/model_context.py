"""Choose complete messages and evidence blocks for a single model request."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


class PromptTooLong(ValueError):
    """The server instructions and the current question must both fit intact."""


def utf8_size(text: str) -> int:
    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class PromptBudget:
    window: int
    output: int
    count_text: Callable[[str], int] = utf8_size
    # Remote serving templates vary. Reserve space for role markers and the
    # reply prefix, and charge each byte of content for byte-backed tokenizers.
    per_message: int = 8
    template: int = 64

    def cost(self, text: str) -> int:
        return self.per_message + self.count_text(text)


def fit_prompt(
    budget: PromptBudget, system: str, question: str,
    history: Sequence[dict[str, str]], blocks: Sequence[tuple[str, int | None]],
    *, included: list[int] | None = None,
) -> tuple[list[dict[str, str]], set[int]]:
    """Keep the full question, whole evidence records and a suffix of complete turns."""
    available = budget.window - budget.output - budget.template - budget.cost(system)
    if budget.cost(question) > available:
        raise PromptTooLong("This question exceeds the selected model's context window. Shorten it or select a model with more context.")

    offered: set[int] = set()
    selected: list[str] = []
    user_text = question
    for index, (text, number) in enumerate(blocks):
        candidate = "\n\n".join([*selected, text, question])
        if budget.cost(candidate) <= available:
            selected.append(text)
            if included is not None:
                included.append(index)
            user_text = candidate
            if number is not None:
                offered.add(number)
    remaining = available - budget.cost(user_text)

    # Abandoned requests can leave a standalone user message. An assistant
    # answer at the start of the DB window can likewise have lost its question.
    # Only intact exchanges should be presented to the model as past dialogue.
    kept: list[dict[str, str]] = []
    for i in range(len(history) - 1, 0, -1):
        user, assistant = history[i - 1], history[i]
        if user["role"] != "user" or assistant["role"] != "assistant":
            continue
        cost = budget.cost(user["content"]) + budget.cost(assistant["content"])
        if cost > remaining:
            break
        remaining -= cost
        kept.extend((assistant, user))
    return [{"role": "system", "content": system}, *reversed(kept), {"role": "user", "content": user_text}], offered



def select_memory_blocks(
    budget: PromptBudget,
    blocks: Sequence[tuple[str, int]],
    token_limit: int,
) -> list[str]:
    """Select whole memory records within a separate deterministic token budget.

    Blocks carry an integer priority and are considered highest-priority first.
    The caller must apply user and project authorization before selection.
    """
    if token_limit <= 0:
        return []
    selected: list[str] = []
    used = 0
    for text, _priority in sorted(blocks, key=lambda item: item[1], reverse=True):
        cost = budget.cost(text)
        if used + cost > token_limit:
            continue
        selected.append(text)
        used += cost
    return selected
