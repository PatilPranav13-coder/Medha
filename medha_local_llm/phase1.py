"""Optional v7 readout for bounded arithmetic and explicit evidence questions."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

try:
    from .column_math import EXPRESSION
    from .conversation_pointer import ConversationPointer
    from .operation import arithmetic_request, read
    from .recovery_pointer import Classifier, Plan
except ImportError:
    from column_math import EXPRESSION
    from conversation_pointer import ConversationPointer
    from operation import arithmetic_request, read
    from recovery_pointer import Classifier, Plan

VERSION = 7
DEPTH = 8
ANSWERS = ("Yes", "No", "Unknown")
BASE = 82  # 0 through 81 are possible digit products.
LIMIT = 4
MIN_PROBABILITY = 0.95
DIGITS = r"(0|[1-9][0-9]{0,5})"
MULTIPLY = re.compile(
    rf"(?:(?:what is|compute|calculate|evaluate) )?{DIGITS} *(?:\*|×|x|times|multiplied by) *{DIGITS}[.?]?",
    re.I | re.ASCII,
)
BATCH = re.compile(
    rf"(?:there are )?{DIGITS} ([a-z]+) (?:contain|carry|have|hold|with) {DIGITS} ([a-z]+) each[.]"
    r"(?: (?:add|include) (0|[1-9][0-9]{0,5}) more \4[.])?"
    r" how many \4(?: altogether| in total| are there| are there in total)?[?]",
    re.I | re.ASCII,
)
EACH = re.compile(
    rf"each of (?:the )?{DIGITS} ([a-z]+) (?:has|holds|contains) {DIGITS} ([a-z]+)[.] how many \4(?: altogether| in total)?[?]",
    re.I | re.ASCII,
)
NAME = r"([A-Z][a-z]{1,23})"
ATTR = r"([a-z]{2,24})"
FACT = re.compile(rf"{NAME} (is|was) (not )?{ATTR}")
DISTRACTOR = re.compile(rf"{NAME} (?:likes|enjoys) {ATTR}")
ASK = re.compile(rf"(Is|Was) {NAME} (not )?{ATTR}\?")
INDIRECT = re.compile(
    rf"(?:Is it (?:true|known) that|Can you tell whether|Does (?:this mean|it follow that)|Can we assume that|Might we conclude that) {NAME} (is|was) (not )?{ATTR}\?"
)
RESERVED = {
    "He",
    "She",
    "It",
    "We",
    "You",
    "They",
    "That",
    "This",
    "What",
    "Which",
    "There",
    "Who",
    "No",
    "One",
    "Someone",
    "Everyone",
    "Nobody",
    "Something",
}


@dataclass(frozen=True)
class Product:
    left: int
    right: int
    extra: int = 0


@dataclass(frozen=True)
class Equation:
    coefficient: int
    constant: int
    total: int


LINEAR = re.compile(rf"solve (?:for x: )?{DIGITS} *x *\+ *{DIGITS} *= *{DIGITS}[.?]?", re.I | re.ASCII)
DIVIDE = re.compile(
    rf"(?:(?:what is|compute|calculate|evaluate) )?{DIGITS} *(?:/|÷|divided by) *{DIGITS}[.?]?", re.I | re.ASCII
)


def equation(text: str) -> Equation | None:
    if (m := LINEAR.fullmatch(text)) and int(m[1]):
        return Equation(int(m[1]), int(m[2]), int(m[3]))
    if (m := DIVIDE.fullmatch(text)) and int(m[2]):
        return Equation(int(m[2]), 0, int(m[1]))
    return None


def product(text: str) -> Product | None:
    if m := MULTIPLY.fullmatch(text):
        return Product(int(m[1]), int(m[2]))
    if m := BATCH.fullmatch(text) or EACH.fullmatch(text):
        if m[2].lower() == m[4].lower():
            return None
        return Product(int(m[1]), int(m[3]), int(m[5] or 0) if m.re is BATCH else 0)
    return None


Fact = tuple[str, str, bool]


@dataclass(frozen=True)
class Evidence:
    facts: tuple[Fact, ...]
    query: Fact

    def encode(self) -> list[int]:
        # Relative identities allow unseen names. The network must identify
        # the relevant conjunction, handle polarity and aggregate the facts.
        name, attr, neg = self.query
        ids = []
        for who, prop, negative in self.facts:
            ids.extend([21 + int(name == who), 23 + int(attr == prop), 25 + int(negative)])
        return ids + [27 + int(neg), 29]


def evidence(text: str) -> Evidence | None:
    parts = text.split(". ")
    if not 2 <= len(parts) <= LIMIT + 1:
        return None
    if m := ASK.fullmatch(parts[-1]):
        tense, name, negative, attr = m.groups()
    elif m := INDIRECT.fullmatch(parts[-1]):
        name, tense, negative, attr = m.groups()
    else:
        return None
    if name in RESERVED:
        return None
    facts = []
    for part in parts[:-1]:
        if m := FACT.fullmatch(part):
            if m[1] in RESERVED or m[2] != tense.lower():
                return None
            facts.append((m[1], m[4], bool(m[3])))
        elif not DISTRACTOR.fullmatch(part):
            return None
    if not facts:
        return None
    return Evidence(tuple(facts), (name, attr, bool(negative)))


def digit_pair(a: int, b: int) -> list[int]:
    return [a, 10 + b, 20]


class Reasoner(nn.Module):
    """A separately trainable Transformer initialized from the previous decoder."""

    def __init__(self, blocks: nn.ModuleList):
        super().__init__()
        if len(blocks) < DEPTH:
            raise ValueError("Reasoning requires eight source blocks.")
        width = blocks[-1].attention_norm.weight.numel()
        self.blocks = deepcopy(blocks[-DEPTH:])
        self.embed = nn.Embedding(30, width)
        self.norm = nn.LayerNorm(width)
        self.classify = nn.Linear(width, BASE + len(ANSWERS))

    def forward(self, ids: Tensor) -> Tensor:
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)[0]
        return self.classify(self.norm(x[:, -1]))

    @torch.no_grad()
    def infer(self, rows: list[list[int]]) -> list[tuple[float, int]]:
        x = torch.tensor(rows, dtype=torch.long, device=self.embed.weight.device)
        p, labels = self(x).softmax(-1).max(1)
        return list(zip(p.tolist(), labels.tolist(), strict=True))


def verify(task: Product | Equation | Evidence, answer: str) -> bool:
    """Verify only. Never convert a failed prediction into a corrected answer."""
    if isinstance(task, Product):
        return answer == str(task.left * task.right + task.extra)
    if isinstance(task, Equation):
        return bool(
            task.coefficient
            and re.fullmatch(r"-?(?:0|[1-9][0-9]{0,5})", answer)
            and task.coefficient * int(answer) + task.constant == task.total
        )
    name, prop, negative = task.query
    votes = {n for a, b, n in task.facts if (a, b) == (name, prop)}
    if not votes:
        return answer == "Unknown"
    if len(votes) > 1:
        return False
    return answer == ("Yes" if negative in votes else "No")


class PhasePointer(ConversationPointer):
    def __init__(self, vocab, blocks: nn.ModuleList):
        super().__init__(vocab)
        self.reasoner = Reasoner(blocks)
        # Adding this classifier must not change minibatch selection.
        with torch.random.fork_rng(devices=[]):
            self.reader = Classifier(4)

    def multiply(self, task: Product) -> tuple[str, float] | None:
        # Compose single-digit predictions using the v4 learned carry cell.
        # Only shifting by decimal place is performed by the controller.
        left, right = str(task.left), str(task.right)
        pairs = [digit_pair(int(a), int(b)) for a in left for b in right]
        outputs = iter(self.reasoner.infer(pairs))
        total = str(task.extra)
        confidence = 1.0
        for i in range(len(left)):
            for j in range(len(right)):
                p, value = next(outputs)
                if p < MIN_PROBABILITY or value >= BASE:
                    return None
                confidence = min(p, confidence)
                if not value:
                    continue
                part = str(value) + "0" * (len(left) + len(right) - 2 - i - j)
                expr = EXPRESSION.fullmatch(total + "+" + part)
                if not expr:
                    return None
                total, p = self.column.solve(expr)
                if not total or p < 0.9:
                    return None
                confidence = min(confidence, p)
        return total, confidence

    def divide(self, task: Equation) -> tuple[str, float] | None:
        # Integer long division with the inherited neural borrow cell.
        # Bound execution even if the cell is unreliable or the input is corrupt.
        expr = EXPRESSION.fullmatch(f"{task.total}-{task.constant}")
        if not expr or task.coefficient <= 0:
            return None
        difference, confidence = self.column.solve(expr)
        if not difference or confidence < 0.9:
            return None
        result = ""
        rest = "0"
        for digit in difference.lstrip("-"):
            rest = str(int(rest + digit))
            for quotient in range(10):
                if int(rest) < task.coefficient:
                    result += str(quotient)
                    break
                expr = EXPRESSION.fullmatch(f"{rest}-{task.coefficient}")
                if not expr:
                    return None
                rest, p = self.column.solve(expr)
                if not rest.isdecimal() or p < 0.9:
                    return None
                confidence = min(p, confidence)
            else:
                return None
        if rest != "0":
            return None
        sign = "-" if difference.startswith("-") else ""
        return sign + str(int(result)), confidence

    @torch.no_grad()
    def propose(self, task: Product | Equation | Evidence) -> tuple[str, float] | None:
        if isinstance(task, Product):
            return self.multiply(task)
        if isinstance(task, Equation):
            return self.divide(task)
        p, label = self.reasoner.infer([task.encode()])[0]
        if label < BASE or p < MIN_PROBABILITY:
            return None
        return ANSWERS[label - BASE], p

    @torch.no_grad()
    def interpret(self, text: str) -> Product | Equation | Evidence | None:
        if len(text) > 360:
            return None
        direct = product(text) or equation(text) or evidence(text)
        if direct is not None:
            return direct
        if not arithmetic_request(text):
            return None
        parsed = read(text)
        if parsed is None:
            return None
        ids, a, b = parsed
        ((prob, label),) = self.reader.predict([ids])
        if prob < 0.99 or label == 0:
            return None
        if label == 1:
            return Product(a, b)
        return Equation(b, 0, a) if label == 2 else Equation(a, 0, b)

    @torch.no_grad()
    def select_history(self, messages: tuple[str, ...], history: tuple[tuple[int, ...], ...]) -> Plan | None:
        text = messages[-1].strip()
        if len(text) <= 360:
            task = self.interpret(text)
            if task is not None:
                result = self.propose(task)
                if result and verify(task, result[0]):
                    return self._plan(*result)
                return None
        return super().select_history(messages, history)
