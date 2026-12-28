"""Offline structural checks for the starter fragments. Never execute a submission."""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser


def clean(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(eq=False)
class Element:
    tag: str
    attrs: dict[str, str]
    parent: Element | None
    hidden: bool
    text: list[str] = field(default_factory=list)

    def inside(self, ancestor: Element) -> bool:
        node = self.parent
        while node is not None:
            if node is ancestor:
                return True
            node = node.parent
        return False

    def visible_text(self) -> str:
        return clean("".join(self.text))


class Fragment(HTMLParser):
    """Preserve label associations, visibility and ancestry in the submitted fragment."""

    void = set("area base br col embed hr img input link meta param source track wbr".split())

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[Element] = []
        self.elements: list[Element] = []
        self.ids: dict[str, Element] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if len(a) != len(attrs) or len(self.stack) >= 64 or len(self.elements) >= 512:
            raise ValueError("Invalid or oversized fragment")
        parent = self.stack[-1] if self.stack else None
        style = re.sub(r"\s+", "", a.get("style", "").lower())
        hidden = (tag in {"template", "script", "style", "head", "noscript"}
                  or "hidden" in a or "inert" in a or a.get("aria-hidden", "").lower() == "true"
                  or "display:none" in style or "visibility:hidden" in style
                  or (parent is not None and parent.hidden))
        node = Element(tag, a, parent, hidden)
        if key := a.get("id"):
            if key in self.ids:
                raise ValueError("Ambiguous label target")
            self.ids[key] = node
        if not hidden:
            self.elements.append(node)
        if tag not in self.void:
            self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack.pop().tag != tag:
            raise ValueError("Unbalanced fragment")

    def handle_data(self, data: str) -> None:
        if self.stack and not self.stack[-1].hidden:
            for node in self.stack:
                node.text.append(data)

    def name(self, node: Element) -> str:
        attrs = node.attrs
        if refs := attrs.get("aria-labelledby"):
            if any(key not in self.ids for key in refs.split()):
                raise ValueError("unknown label reference")
            return clean(" ".join(self.ids[k].visible_text() for k in refs.split()))
        if "aria-label" in attrs:
            return clean(attrs["aria-label"])
        if node.tag == "input":
            for label in self.elements:
                if label.tag == "label":
                    target = label.attrs.get("for")
                    if (target and self.ids.get(target) is node) or (target is None and node.inside(label)):
                        return label.visible_text()
        return node.visible_text()


def html_matches(source: str, checks: dict) -> bool:
    doc = Fragment()
    doc.feed(source)
    doc.close()
    if doc.stack:
        return False
    nodes = doc.elements
    terms = [clean(t) for t in checks["text"]]
    match checks["tags"]:
        case ["nav", "a"]:
            return any(sorted(doc.name(a) for a in nodes if a.tag == "a" and a.inside(nav)
                              and a.attrs.get("href", "").strip()) == sorted(terms)
                       for nav in nodes if nav.tag == "nav")
        case ["label", "input"]:
            return any(n.tag == "input" and n.attrs.get("type", "").lower() == "email"
                       and doc.name(n) == terms[0] for n in nodes)
        case ["button"]:
            return any(n.tag == "button" and n.visible_text() == doc.name(n) == terms[0] for n in nodes)
        case ["main", "h1"]:
            return any(h.inside(main) and re.fullmatch("h[1-6]", h.tag) and doc.name(h) == terms[0]
                       for main in nodes if main.tag == "main" for h in nodes)
        case ["ul", "li"]:
            return any(sorted(doc.name(n) for n in nodes if n.tag == "li" and n.parent is ul) == sorted(terms)
                       for ul in nodes if ul.tag == "ul")
    return False


# Only one level of media nesting is needed. Reject unsupported syntax instead
# of letting a selector, quoted example or unrelated media query satisfy a task.
BLOCK = re.compile(r"([^{}]+)\{((?:[^{}]|\{[^{}]*\})*)\}")
NARROW = re.compile(r"@media\s*(?:screen\s+and\s+)?\(\s*(?:max-width\s*:\s*(?:599|600)|width\s*<\s*600)px\s*\)")


def declarations(source: str, target: str, *, media: bool) -> dict[str, str]:
    result: dict[str, str] = {}
    pos = 0
    while pos < len(source):
        block = BLOCK.match(source, pos)
        if not block:
            raise ValueError("Invalid block")
        selectors, body = (group.strip() for group in block.groups())
        pos = block.end()
        if selectors.startswith("@media"):
            if media and NARROW.fullmatch(selectors.lower()):
                result.update(declarations(body, target, media=False))
        elif not media and target in [s.strip() for s in selectors.split(",")]:
            if "{" in body:
                raise ValueError("Unexpected nesting")
            for item in body.split(";"):
                if item.strip():
                    prop, value = item.split(":", 1)
                    result[clean(prop)] = clean(value)
    return result


def css_matches(source: str, rules: list) -> bool:
    css = re.sub(r"/\*.*?\*/", "", source, flags=re.S).strip()
    target = rules[-1][0]
    props = declarations(css, target, media=rules[0][0] == "@media")
    if props.get("display") == "none" or props.get("visibility") == "hidden":
        return False
    if target == ".sr-only":
        clip = re.sub(r"\s+", "", props.get("clip", ""))
        return (props.get("position") == "absolute" and props.get("width") == "1px"
                and (clip == "rect(0,0,0,0)" or props.get("clip-path") == "inset(50%)"))
    if target == ".toolbar" and props.get("flex-direction", "row") != "row":
        return False
    for selector, prop, required in rules:
        if selector == "@media":
            continue
        actual = props.get(prop, "")
        if prop in {"border", "outline"}:
            words = actual.split()
            if (len(words) not in {2, 3} or not set(required.split()) <= set(words)
                    or "transparent" in words or props.get(prop + "-color") == "transparent"
                    or props.get(prop + "-style", "solid") != "solid"):
                return False
        elif actual != required:
            return False
    return True


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    source, task = payload["source"], payload["task"]
    try:
        if payload["language"] == "html":
            matched = html_matches(source, task["checks"])
        else:
            matched = css_matches(source, task["rules"])
    except ValueError:
        # Rejected candidate syntax is a scored failure, unlike a worker crash.
        matched = False
    print(json.dumps(matched))
