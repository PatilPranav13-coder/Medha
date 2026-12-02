"""Extract supported Presentation MathML as inert Unicode and LaTeX-style text, in reading order."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator

from datasets.multidisciplinary_papers.prepare import EXCLUDED, words

MML = "{http://www.w3.org/1998/Math/MathML}"
OPEN = "⟦MATH "
CLOSE = " MATH⟧"
MAX_FORMULA = 1600
NOTE = ("English author prose with supported publisher MathML transcribed as delimited Unicode/LaTeX-style text. "
        "Unsupported formula paragraphs, images, tables and quoted material omitted. "
        "Source: U.S. National Library of Medicine, PMC Open Data, frozen article version; later revisions may exist.")
FONT = {"bold": "mathbf", "normal": "mathrm", "italic": "mathit", "double-struck": "mathbb",
        "script": "mathcal", "fraktur": "mathfrak", "monospace": "mathtt", "sans-serif": "mathsf",
        "bold-italic": "boldsymbol"}
DECORATIVE = {"id", "display", "displaystyle", "scriptlevel", "mathsize", "mathcolor", "stretchy",
              "symmetric", "fence", "separator", "form", "lspace", "rspace", "largeop", "movablelimits",
              "accent", "accentunder", "minsize", "maxsize", "dir", "mathvariant"}


class Unsupported(ValueError):
    """Omit the encompassing block if its meaning cannot be preserved."""


def literal(value: str) -> str:
    # Input is mathematical data. Never interpolate author-supplied control sequences.
    if any(c in value for c in "\\#%$^⟦⟧") or any(ord(c) < 32 for c in value):
        raise Unsupported("Unsupported token literal")
    return value.replace("{", r"\{").replace("}", r"\}").replace("_", r"\_")


def render(node: ET.Element, depth: int = 0) -> str:
    if depth > 48 or not node.tag.startswith(MML):
        raise Unsupported("Unsupported namespace or depth")
    tag = node.tag[len(MML):]
    # Layout hints on the root do not modify the expression tree. The alternate
    # image is never fetched, rendered or included in training.
    extra = {"math": {"overflow", "altimg", "alttext"}, "mfenced": {"open", "close", "separators"},
             "mspace": {"width", "height", "depth", "linebreak"},
             "mtable": {"columnalign", "rowalign", "columnspacing", "rowspacing"},
             "mtr": {"columnalign", "rowalign"}, "mtd": {"columnalign", "rowalign"},
             "mfrac": {"bevelled"}}.get(tag, set())
    if set(node.attrib) - DECORATIVE - extra or node.get("dir", "ltr") != "ltr":
        raise Unsupported("Unsupported MathML attribute")
    if tag == "mspace" or (tag in {"mo", "mtext"} and (node.text or "").isspace()):
        if len(node):
            raise Unsupported("Mixed spacing element")
        return " "
    if tag in {"mi", "mn", "mo", "mtext"}:
        if len(node) or not (value := (node.text or "").strip()):
            raise Unsupported("Empty or mixed leaf")
        value = literal(value)
        if tag == "mtext":
            value = r"\text{" + value + "}"
        elif tag == "mi" and len(value) > 1 and "mathvariant" not in node.attrib:
            value = r"\mathrm{" + value + "}"
    elif tag == "semantics":
        if not len(node) or any(c.tag not in {MML+"annotation", MML+"annotation-xml"} for c in list(node)[1:]):
            raise Unsupported("Ambiguous alternative representation")
        value = render(node[0], depth+1)
    else:
        if (node.text or "").strip() or any((c.tail or "").strip() for c in node):
            raise Unsupported("Unexpected mixed mathematics")
        children = [render(c, depth+1) for c in node]
        if not children:
            raise Unsupported("Missing mathematical operands")
        args = ["{" + c + "}" for c in children]
        if tag in {"math", "mrow", "mstyle"}:
            value = " ".join(children)
        elif tag == "mfrac" and len(args) == 2:
            value = r"\frac" + "".join(args)
        elif tag == "msqrt":
            value = r"\sqrt{" + " ".join(children) + "}"
        elif tag == "mroot" and len(args) == 2:
            value = r"\sqrt[" + children[1] + "]" + args[0]
        elif tag in {"msub", "msup"} and len(args) == 2:
            value = args[0] + ("_" if tag == "msub" else "^") + args[1]
        elif tag == "msubsup" and len(args) == 3:
            value = args[0] + "_" + args[1] + "^" + args[2]
        elif tag in {"mover", "munder"} and len(args) == 2:
            value = (r"\overset" if tag == "mover" else r"\underset") + args[1] + args[0]
        elif tag == "munderover" and len(args) == 3:
            value = r"\overset" + args[2] + "{" + r"\underset" + args[1] + args[0] + "}"
        elif tag == "mfenced":
            sep = "".join(node.get("separators", ",").split())
            value = literal(node.get("open", "(")) + "".join(
                (literal(sep[min(i-1, len(sep)-1)]) if i and sep else "") + child
                for i, child in enumerate(children)) + literal(node.get("close", ")"))
        elif tag == "mtd":
            value = " ".join(children)
        elif tag == "mtr" and all(c.tag == MML+"mtd" for c in node):
            value = " & ".join(children)
        elif tag == "mtable" and all(c.tag == MML+"mtr" for c in node) and len({len(c) for c in node}) == 1:
            value = r"\begin{matrix}" + r" \\ ".join(children) + r"\end{matrix}"
        else:
            raise Unsupported("Unsupported operator or arity")
    variant = node.get("mathvariant")
    if variant is not None:
        if variant not in FONT:
            raise Unsupported("Unsupported mathematical alphabet")
        value = "\\" + FONT[variant] + "{" + value + "}"
    if len(value) > MAX_FORMULA:
        raise Unsupported("Oversized formula")
    return value


def formula(node: ET.Element) -> str:
    # Inspect one primary representation. Image and TeX alternatives can repeat it.
    options = [node] if node.tag == MML+"math" else list(node.iter(MML+"math"))
    if len(options) != 1:
        raise Unsupported("Missing or ambiguous MathML")
    return OPEN + render(options[0]) + CLOSE


def inline(node: ET.Element) -> str:
    tag = node.tag.split("}")[-1]
    if tag in {"inline-formula", "disp-formula", "math"}:
        label = words(node.find("label"))
        return " " + (label + " " if label else "") + formula(node) + " "
    if tag == "sub" or tag == "sup":
        if any(c.tag not in {"italic", "bold"} for c in node.iter() if c is not node):
            raise Unsupported("Mixed prose script")
        return ("_{" if tag == "sub" else "^{") + literal(words(node)) + "}"
    if tag in EXCLUDED or tag in {"alternatives", "tex-math"}:
        raise Unsupported("Excluded third-party or alternative content")
    return (node.text or "") + "".join(inline(c) + (c.tail or "") for c in node)


def blocks(node: ET.Element) -> Iterator[str]:
    tag = node.tag.split("}")[-1]
    if tag in {"p", "disp-formula"}:
        try:
            value = " ".join(inline(node).split())
        except Unsupported:
            return
        if "@" not in value and (len(value) >= 100 or OPEN in value):
            yield value
        return
    if tag in EXCLUDED:
        return
    for child in node:
        yield from blocks(child)


def math_count(text: str) -> int:
    return text.count(OPEN)


SPANS = re.compile(re.escape(OPEN) + "(.*?)" + re.escape(CLOSE))


def relation_count(text: str) -> int:
    """Count relations separately from isolated symbols, units and standalone fractions."""
    return sum(bool(re.search(r"[=≈≃≅≡<>≤≥≠∝]", span)) for span in SPANS.findall(text))


def quantitative(text: str) -> bool:
    return relation_count(text) > 0
