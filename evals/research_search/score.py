"""Score stored evidence independently of the production citation validator."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from websearch.answer import citations_in_prose
from websearch.providers import public_source_host

from .bank import Question


# Keep the scorer independent from the app. A refusal followed by a claim
# about an unavailable observation must fail the negative control.
_ABSTENTIONS = {
    "I don't know from the available sources.",
    "I don't know from the available sources. Try a more specific question or add a relevant project document.",
    "I couldn't verify matching publications in the available catalogues.",
}


@dataclass
class Result:
    id: str
    domain: str
    kind: str
    seconds: float | None = None
    error: str = ""
    provider: str = ""
    references: int = 0
    nonexistent: int = 0
    malformed: int = 0
    valid: bool = False
    verbatim: bool | None = None
    concepts: bool = False
    abstained: bool = False
    hosts: list[str] = field(default_factory=list)


def _quotes_complete_span(text: str, snippet: str) -> bool:
    """A substring match can change a quantity or drop a negation."""
    # Require both ends to coincide with the snapshot or a sentence boundary.
    snippet = snippet.strip()
    for match in re.finditer(re.escape(text), snippet):
        before, after = snippet[:match.start()], snippet[match.end():]
        if before and not re.search(r"(?:[.!?]\s+|\n+)$", before):
            continue
        if not after or after.startswith("\n") or (text.endswith((".", "!", "?")) and after[0].isspace()):
            return True
    return False


def score(question: Question, saved: dict[str, Any], seconds: float) -> Result:
    result = Result(question.id, question.domain, question.kind, seconds)
    sources = saved.get("sources")
    if not isinstance(saved.get("content"), str) or not isinstance(sources, list):
        result.error = "invalid_saved_message"
        return result
    answer = saved["content"].strip()
    provider = saved.get("model_provider")
    if provider not in ("native", "ollama", "openai-compatible", "extractive"):
        result.error = "invalid_provider"
        return result
    result.provider = provider
    by_number = {}
    hosts = set()
    for source in sources:
        number = source.get("n") if isinstance(source, dict) else None
        host = public_source_host(source.get("url")) if isinstance(source, dict) else ""
        if (type(number) is not int or number < 1 or number in by_number or not host
                or not isinstance(source.get("title"), str) or not source["title"].strip()
                or not isinstance(source.get("snippet", ""), str)):
            result.error = "invalid_source_snapshot"
            return result
        by_number[number] = source
        hosts.add(host)
    result.hosts = sorted(hosts)
    used = set()
    # Count bracketed numeric-looking references, including invalid ranges or link targets.
    for match in re.finditer(r"\[([^\[\]\n]*)\]", answer):
        body = match[1]
        if not re.match(r"\s*(?:[SD]\s*)?[+-]?\d", body, re.I):
            continue
        result.references += 1
        identifiers = [int(n) for n in re.findall(r"\d{1,12}", body)]
        result.nonexistent += sum(n not in by_number for n in identifiers)
        if not re.fullmatch(r"[1-9][0-9]{0,3}", body) or answer[match.end():].startswith(("(", "[", ":")):
            result.malformed += 1
        else:
            used.add(int(body))
    # Extracts use a plain-text renderer. Model responses go through Markdown.
    if provider != "extractive" and not citations_in_prose(answer):
        result.malformed += 1
    substance = re.sub(r"\[[1-9][0-9]{0,3}\]", "", answer)
    result.valid = (
        bool(used) and used == set(by_number) and not (result.nonexistent or result.malformed)
        and any(character.isalnum() for character in substance)
    )
    result.abstained = not sources and answer in _ABSTENTIONS
    if result.provider == "extractive":
        chunks = [line.strip() for line in answer.splitlines() if line.strip()]
        result.verbatim = result.valid and bool(chunks)
        for chunk in chunks:
            tail = re.fullmatch(r"(.+?)\s+\[([1-9]\d{0,3})\]", chunk)
            record = by_number.get(int(tail[2])) if tail else None
            if not record or not tail:
                result.verbatim = False
                break
            text = tail[1].strip()
            # Only catalogue records can ground a publication title without an abstract.
            title_match = record.get("kind") in {"academic", "preprint"} and text == record["title"]
            if not title_match and not _quotes_complete_span(text, record.get("snippet") or ""):
                result.verbatim = False
                break
    if question.kind == "publication":
        result.concepts = result.valid and all(
            source.get("kind") in {"academic", "preprint"} and all(re.search(term, source["title"], re.I) for term in question.concepts)
            for source in sources
        )
    elif question.kind == "fact":
        result.concepts = result.valid and all(re.search(term, answer, re.I) for term in question.concepts)
    return result


def summarize(rows: list[Result]) -> dict[str, Any]:
    expected = [row for row in rows if row.kind != "unanswerable"]
    controls = [row for row in rows if row.kind == "unanswerable"]
    extracts = [row for row in expected if row.provider == "extractive" and row.valid]
    times = sorted(row.seconds for row in rows if row.seconds is not None)
    return {
        "attempts": len(rows), "errors": sum(bool(row.error) for row in rows),
        "answerable": len(expected), "valid_answers": sum(row.valid for row in expected),
        "references": sum(row.references for row in rows), "nonexistent": sum(row.nonexistent for row in rows),
        "malformed": sum(row.malformed for row in rows), "cited_extracts": len(extracts),
        "verbatim_extracts": sum(row.verbatim is True for row in extracts),
        "concept_matches": sum(row.concepts for row in expected), "controls": len(controls),
        "correct_abstentions": sum(row.abstained for row in controls), "timed_requests": len(times),
        "p50_seconds": times[math.ceil(0.50 * len(times)) - 1] if times else None,
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None,
    }


def check_failures(summary: dict[str, Any]) -> list[str]:
    """List independent reasons to withhold an automated search pass."""
    failures = []
    if summary["errors"]:
        failures.append("request_or_protocol_error")
    if summary["nonexistent"] or summary["malformed"]:
        failures.append("invalid_references")
    if not summary["answerable"] or summary["valid_answers"] * 100 < 95 * summary["answerable"]:
        failures.append("citation_coverage")
    if summary["cited_extracts"] != summary["verbatim_extracts"]:
        failures.append("unsupported_extract")
    if not summary["controls"] or summary["correct_abstentions"] != summary["controls"]:
        failures.append("abstention_controls")
    p95 = summary["p95_seconds"]
    if (summary["timed_requests"] != summary["attempts"] or p95 is None
            or not math.isfinite(p95) or not 0 <= p95 <= 12):
        failures.append("latency")
    return failures


def markdown(rows: list[Result], environment: str) -> str:
    total = summarize(rows)
    failures = check_failures(total)
    status = "Failed checks: " + ", ".join(failures) if failures else "Automated checks passed."
    lines = ["# Research search evaluation", "", environment, "", status, "",
             f"Valid cited answers: {total['valid_answers']}/{total['answerable']}. "
             f"Nonexistent references: {total['nonexistent']}. Malformed references: {total['malformed']}.",
             f"Verbatim cited extracts: {total['verbatim_extracts']}/{total['cited_extracts']}. "
             f"Expected concepts: {total['concept_matches']}/{total['answerable']}.",
             f"Correct abstentions: {total['correct_abstentions']}/{total['controls']}. "
             f"Request or protocol errors: {total['errors']}/{total['attempts']}.",
             f"Timed chat requests: {total['timed_requests']}. p50 {total['p50_seconds']} s, p95 {total['p95_seconds']} s.",
             "", "| Case | Valid citations | Verbatim extract | Concept check | Abstained | Seconds | Error |",
             "|---|---|---|---|---|---:|---|"]
    for row in rows:
        concepts = str(row.concepts) if row.kind != "unanswerable" else "—"
        verbatim = str(row.verbatim) if row.verbatim is not None else "—"
        lines.append(f"| {row.id} | {row.valid} | {verbatim} | {concepts} | {row.abstained} | {row.seconds} | {row.error} |")
    return "\n".join(lines) + "\n"
