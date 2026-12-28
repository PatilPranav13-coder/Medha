"""Pure file, revision, export, and static-preview operations for Studio."""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import zipfile
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import Any

from app.models import utc_now
from app.studio.template import TEMPLATE_ID, experiment_tracker

MAX_FILE_BYTES = 96 * 1024
MAX_PROJECT_BYTES = 256 * 1024
MAX_FILES = 50
MAX_REVISIONS = 25
MAX_STORED_BYTES = 4 * 1024 * 1024
MANIFEST_NAME = "medha-manifest.json"
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def validate_path(path: str) -> str:
    if not path or len(path) > 180 or not re.fullmatch(r"[A-Za-z0-9_./-]+", path):
        raise ValueError("Use a relative filename containing letters, digits, dots, hyphens, or underscores.")
    parts = path.split("/")
    if len(parts) > 6 or any(part in {"", ".", "..", ".git"} or part.endswith(".") for part in parts):
        raise ValueError("Absolute paths, empty segments, traversal, and .git paths are not allowed.")
    if any(part.split(".", 1)[0].upper() in _RESERVED for part in parts):
        raise ValueError("Reserved device filenames are not allowed.")
    if path.casefold() == MANIFEST_NAME or any(part.casefold() == ".git" for part in parts):
        raise ValueError("This filename is reserved for Studio metadata.")
    if str(PurePosixPath(path)) != path:
        raise ValueError("Use a canonical relative filename.")
    return path


def validate_files(files: dict[str, str]) -> None:
    if not files or len(files) > MAX_FILES:
        raise ValueError(f"Keep between 1 and {MAX_FILES} source files.")
    total = 0
    canonical = set()
    for path, content in files.items():
        validate_path(path)
        if path.casefold() in canonical:
            raise ValueError("Filenames must be distinct on case-insensitive filesystems.")
        canonical.add(path.casefold())
        if not isinstance(content, str) or "\x00" in content:
            raise ValueError("Source files must be UTF-8 text without null bytes.")
        size = len(content.encode("utf-8"))
        if size > MAX_FILE_BYTES:
            raise ValueError(f"Each source file is limited to {MAX_FILE_BYTES // 1024} KiB.")
        total += size
    for path in canonical:
        if any("/".join(path.split("/")[:index]) in canonical for index in range(1, len(path.split("/")))):
            raise ValueError("A file cannot also be a directory.")
    if total > MAX_PROJECT_BYTES:
        raise ValueError(f"The source bundle is limited to {MAX_PROJECT_BYTES // 1024} KiB.")


def file_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def source_hash(files: dict[str, str]) -> str:
    hashes = {path: file_hash(content) for path, content in sorted(files.items())}
    return file_hash(json.dumps(hashes, sort_keys=True, separators=(",", ":")))


def encode_state(state: dict[str, Any]) -> str:
    # ASCII escaping makes SQL length(content) a portable byte count on SQLite
    # and PostgreSQL while preserving Unicode exactly when decoded.
    content = json.dumps(state, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    if len(content.encode("utf-8")) > MAX_STORED_BYTES:
        raise ValueError("The revision archive reached its 4 MiB limit. Export it before starting another app.")
    return content


def create_state(name: str, brief: str) -> dict[str, Any]:
    files = experiment_tracker(name, brief)
    validate_files(files)
    return {"schema_version": 1, "template": TEMPLATE_ID, "generation_method": "reviewed_template",
            "brief": brief, "revisions": [{"revision": 1, "created_at": utc_now().isoformat(),
                                             "change": "Create reviewed experiment-tracker template",
                                             "sha256": source_hash(files), "files": files}]}


def revision_at(state: dict[str, Any], revision: int | None = None) -> dict[str, Any]:
    snapshots = state["revisions"]
    if revision is None:
        return snapshots[-1]
    if not 1 <= revision <= len(snapshots):
        raise ValueError("Revision not found.")
    return snapshots[revision - 1]


def append_revision(state: dict[str, Any], files: dict[str, str], change: str) -> dict[str, Any]:
    validate_files(files)
    if len(state["revisions"]) >= MAX_REVISIONS:
        raise ValueError(f"The {MAX_REVISIONS}-revision limit is reached. Export this archive before starting another app.")
    snapshot = {"revision": len(state["revisions"]) + 1, "created_at": utc_now().isoformat(),
                "change": change, "sha256": source_hash(files), "files": files}
    result = {**state, "revisions": [*state["revisions"], snapshot]}
    encode_state(result)
    return result


def export_zip(state: dict[str, Any], app_id: str, name: str, revision: int | None) -> bytes:
    selected = revision_at(state, revision)
    files = selected["files"]
    validate_files(files)
    manifest = {"schema_version": 1, "app_id": app_id, "name": name, "template": state["template"],
                "revision": selected["revision"], "saved_at": selected["created_at"],
                "source_sha256": selected["sha256"], "generation_method": state["generation_method"],
                "validation": "Source export; this edited revision has not been executed by the Nivaru API.",
                "files": {path: {"sha256": file_hash(content), "bytes": len(content.encode("utf-8"))}
                          for path, content in sorted(files.items())}}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, content in sorted({**files, MANIFEST_NAME: json.dumps(manifest, indent=2) + "\n"}.items()):
            entry = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content.encode("utf-8"))
    return output.getvalue()


class StaticHTML(HTMLParser):
    """Render a small HTML allowlist with no executable or navigable content."""

    tags = frozenset({"main", "section", "article", "header", "footer", "nav", "aside", "div", "span", "p",
                      "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "strong", "em", "small", "code",
                      "pre", "form", "label", "input", "button", "textarea", "select", "option", "fieldset", "legend",
                      "table", "thead", "tbody", "tr", "td", "th", "br", "hr", "details", "summary", "a"})
    attributes = frozenset({"class", "id", "title", "role", "aria-label", "type", "placeholder", "value", "disabled",
                            "name", "for", "rows", "cols", "colspan", "rowspan", "min", "max", "step", "required"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.suppress: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "title"}:
            self.suppress = tag
        if self.suppress or tag not in self.tags:
            return
        safe_attrs = "".join(f' {key}="{html.escape(value or "", quote=True)}"'
                             for key, value in attrs if key in self.attributes)
        self.parts.append(f"<{tag}{safe_attrs}>")

    def handle_endtag(self, tag: str) -> None:
        if tag == self.suppress:
            self.suppress = None
            return
        if not self.suppress and tag in self.tags and tag not in {"input", "br", "hr"}:
            self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if not self.suppress:
            self.parts.append(html.escape(data))


def static_preview(files: dict[str, str]) -> str:
    validate_files(files)
    parser = StaticHTML()
    parser.feed(files.get("web/index.html", "<p>No web/index.html file is present.</p>"))
    parser.close()
    css = files.get("web/styles.css", "").replace("<", "\\3c ")
    policy = ("default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; connect-src 'none'; "
              "img-src 'none'; font-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<style>{css}</style></head><body>{''.join(parser.parts)}</body></html>")
