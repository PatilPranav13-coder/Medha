"""Bounded English premises and a neural message-passing layer for signed inference."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import Tensor, nn

try:
    from .recovery_pointer import ASK, FACT, RecoveryPointer, normalized, predicate
except ImportError:
    from recovery_pointer import ASK, FACT, RecoveryPointer, normalized, predicate

MAX_NODES = 18
MAX_CLAUSES = 8
# Keep quantifiers outside the noun phrase. Ambiguous coordination is unsupported.
TERM = r"([a-z]+(?: [a-z]+){0,2})"
ARTICLE = r"(?:an? )?"
UNIVERSAL = re.compile(rf"(every|each|all|no) {TERM} (is|are) {ARTICLE}{TERM}")
CLASS_QUERY = re.compile(rf"is (?:every|each) {TERM} an? {TERM}")
PLURAL_QUERY = re.compile(rf"are all ([a-z]+) {TERM}")
NAME = r"([A-Z][a-z]{0,18})"
MEMBER = re.compile(rf"{NAME} is an? {TERM}")
MEMBER_QUERY = re.compile(rf"[Ii]s {NAME} an? {TERM}")
RESERVED = frozenset(
    "is are a an the or some not no every each all if only unless never and any either neither".split()
)


class Propagator(nn.Module):
    """Learn the two messages that one premise can send to a neighboring node.

    Edges have three channels (forward, reverse, exclusion). States have
    independent positive and negative channels. Contradictions retain both.
    """

    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 2))

    def step(self, edges: Tensor, state: Tensor) -> Tensor:
        inputs = torch.cat([edges, state.unsqueeze(2).expand(-1, -1, edges.size(2), -1)], -1)
        incoming = self.message(inputs).amax(1).sigmoid()
        return torch.maximum(state, incoming)

    def forward(self, edges: Tensor) -> Tensor:
        """Answer all source queries together. At most two traversals of the graph."""
        n = edges.size(0)
        if not 1 <= n <= MAX_NODES or edges.shape != (n, n, 3):
            raise ValueError("Expected a bounded square graph with three edge types.")
        state = edges.new_zeros(n, n, 2)
        state[:, :, 0].fill_diagonal_(1)
        graph = edges.expand(n, -1, -1, -1)
        for _ in range(2 * n):
            state = self.step(graph, state)
        return state


@dataclass
class Problem:
    links: list[tuple[str, str]]
    excludes: list[tuple[str, str]]
    query: tuple[str, str]
    ordered: bool = False
    confidence: float = 1.0

    @torch.no_grad()
    def solve(self, net: Propagator) -> tuple[str, float] | None:
        ids = {v for pair in [*self.links, *self.excludes, self.query] for v in pair}
        if not ids or len(ids) > MAX_NODES:
            return None
        index = {name: i for i, name in enumerate(sorted(ids))}
        edges = next(net.parameters()).new_zeros(len(ids), len(ids), 3)
        for a, b in self.links:
            edges[index[a], index[b], 0] = 1
            edges[index[b], index[a], 1] = 1
        for a, b in self.excludes:
            edges[index[a], index[b], 2] = edges[index[b], index[a], 2] = 1
        scores = net(edges)
        certainty = min(float(torch.maximum(scores, 1 - scores).amin()), self.confidence)
        if not 0.9 <= certainty <= 1:
            return None
        positive, negative = (scores > 0.5).unbind(-1)
        x, y = (index[name] for name in self.query)
        if self.ordered:
            if x == y or any(positive[index[b], index[a]] for a, b in self.links):
                return "Unknown", certainty
            refuted = bool(positive[y, x])
        else:
            # Do not infer existence from 'Every'. Only a named witness can
            # refute a universal, or turn inconsistent premises into a conflict.
            people = [i for label, i in index.items() if label.startswith("@")]
            if any((positive[i] & negative[i]).any() for i in people):
                return "Unknown", certainty
            refuted = any(positive[i, x] and negative[i, y] for i in people)
        answer = "Yes" if positive[x, y] else "No" if refuted else "Unknown"
        return answer, certainty


def clauses(text: str) -> tuple[list[str], str] | None:
    if not 8 <= len(text) <= 600 or not text.isascii() or text.count("?") != 1:
        return None
    text = " ".join(text.split())
    if not text.endswith("?"):
        return None
    text = re.sub(r"^(?:if|suppose|assuming|given that|assume that) +", "", text, flags=re.I)
    segments = re.split(r"(?:[.;,] +|\s+then +)(?=(?:then +)?(?:is|are) )", text, flags=re.I)
    if len(segments) != 2:
        return None
    query = re.sub(r"^then +", "", segments[1], flags=re.I)
    facts = re.split(r"(?:[.;,] +(?:and +)?| +and +)", segments[0], flags=re.I)
    if not 1 <= len(facts) <= MAX_CLAUSES:
        return None
    return facts, query


def taxonomy(facts: list[str], question: str) -> Problem | None:
    question = question.removesuffix("?")
    if match := MEMBER_QUERY.fullmatch(question):
        node, term = match.groups()
        query = ("@" + node, term)
    elif match := CLASS_QUERY.fullmatch(question.lower()) or PLURAL_QUERY.fullmatch(question.lower()):
        query = match.groups()
    else:
        return None
    links, excludes = [], []
    for fact in facts:
        if match := UNIVERSAL.fullmatch(fact.lower()):
            quantifier, a, verb, b = match.groups()
            if quantifier != "no" and (verb == "are") != (quantifier == "all"):
                return None
            (excludes if quantifier == "no" else links).append((a, b))
        elif match := MEMBER.fullmatch(fact):
            node, term = match.groups()
            links.append(("@" + node, term))
        else:
            return None
    if any(RESERVED.intersection(term.split()) for pair in [*links, *excludes, query] for term in pair):
        return None
    return Problem(links, excludes, query)


def comparison(head: RecoveryPointer, facts: list[str], question: str) -> Problem | None:
    """Reuse the frozen predicate lexicon and direction classifier from v4."""
    parsed = [FACT.fullmatch(fact) for fact in facts] + [
        ASK.fullmatch("I" + question[1:]) if question[:3].lower() == "is " else None
    ]
    if not all(parsed):
        return None
    triples = [match.groups() for match in parsed if match]
    known = {bytes(row).rstrip(b"\0") for row in head.accepted_predicates.tolist()} - {b""}
    if any(normalized(rel).encode() not in known for _, rel, _ in triples):
        return None
    predictions = head.order.predict([predicate(rel) for _, rel, _ in triples])
    confidence = min(p for p, _ in predictions)
    families = {(label - 1) // 2 for _, label in predictions}
    if len(families) != 1 or -1 in families:
        return None
    edges = [(a, b) if label % 2 else (b, a) for (a, _, b), (_, label) in zip(triples, predictions, strict=True)]
    return Problem(edges[:-1], [], edges[-1], True, confidence)


# Treat an English subject and an adjective as one proposition. The world
# node is the witness for the asserted facts. Negative facts use exclusions,
# so a false consequent can refute an antecedent, without affirming a converse.
SUBJECT = r"(?:the [a-z]+|[a-z]+)"
ASSERTION = re.compile(rf"({SUBJECT}) is (not )?([a-z]+)")
POLAR = re.compile(rf"is ({SUBJECT}) ([a-z]+)\?")


def implications(text: str) -> Problem | None:
    """Simple material implications with positive antecedents and explicit facts."""
    if not 8 <= len(text) <= 600 or not text.isascii() or "if " not in text.lower():
        return None
    *premises, query = re.split(r"[.;] ", " ".join(text.lower().split()))
    match = POLAR.fullmatch(query)
    if not match or not 2 <= len(premises) <= MAX_CLAUSES:
        return None
    world = "@facts"
    links, excludes = [], []
    rule = fact = False
    for statement in premises:
        origin = world
        if statement.startswith("if "):
            parts = re.split(r", (?:then )?| then ", statement[3:])
            if len(parts) != 2:
                return None
            antecedent, statement = parts
            condition = ASSERTION.fullmatch(antecedent)
            if not condition or condition[2]:
                return None
            origin = f"{condition[1]} {condition[3]}"
            rule = True
        else:
            fact = True
        result = ASSERTION.fullmatch(statement)
        if not result:
            return None
        target = f"{result[1]} {result[3]}"
        (excludes if result[2] else links).append((origin, target))
    if not rule or not fact:
        return None
    question = (world, f"{match[1]} {match[2]}")
    for pair in [*links, *excludes, question]:
        for prop in pair:
            if RESERVED.intersection(prop.removeprefix("the ").split()):
                return None
    return Problem(links, excludes, question)
