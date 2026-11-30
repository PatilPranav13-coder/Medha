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
IMPORTED_TEMPLATE_ID = "agent-reproduction-v1"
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


def _import_proof(files: dict[str, str], proof: dict[str, Any]) -> dict[str, Any]:
    """Check a trusted publisher's bounded proof without executing its sources.

    Only an internal publisher may create this state. This is structural and
    content-binding validation; the publisher verifies database ownership and
    the original worker records before it calls this pure helper.
    """
    required = {"run_id", "contract_sha256", "workspace_sha256", "tested_files",
                "verification", "browser_interaction"}
    if not isinstance(proof, dict) or set(proof) != required:
        raise ValueError("Invalid imported source evidence.")
    if (not isinstance(proof["run_id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", proof["run_id"])
            or any(not isinstance(proof[key], str) or not re.fullmatch(r"[a-f0-9]{64}", proof[key])
                   for key in ("contract_sha256", "workspace_sha256"))
            or proof["browser_interaction"] != "unverified"):
        raise ValueError("Invalid imported source evidence.")
    tested = proof["tested_files"]
    if not isinstance(tested, dict) or not tested or not set(tested) <= set(files):
        raise ValueError("Imported source evidence does not match its files.")
    if any(not isinstance(digest, str) or digest != file_hash(files[path]) for path, digest in tested.items()):
        raise ValueError("Imported source evidence does not match its files.")
    workspace = json.dumps({path: files[path] for path in tested}, ensure_ascii=False,
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    if file_hash(workspace) != proof["workspace_sha256"]:
        raise ValueError("Imported workspace evidence does not match its files.")
    verification = proof["verification"]
    checks = verification.get("checks") if isinstance(verification, dict) else None
    if (not isinstance(verification, dict) or verification.get("status") != "verified"
            or not isinstance(checks, list) or not 1 <= len(checks) <= 20
            or any(not isinstance(check, dict) or check.get("status") != "pass" for check in checks)
            or not any(check.get("assurance") == "deterministic" for check in checks)):
        raise ValueError("Passing recorded verification is required for imported sources.")
    reviews = [check for check in checks if check.get("name") == "code_review_check"]
    if not reviews or not any(
        isinstance(check.get("evidence"), dict)
        and isinstance(check["evidence"].get("binding"), dict)
        and check["evidence"]["binding"].get("input_sha256") == proof["workspace_sha256"]
        and check["evidence"]["binding"].get("output_sha256") == proof["workspace_sha256"]
        for check in reviews
    ):
        raise ValueError("Passing code review must describe the imported workspace.")
    encoded = json.dumps(proof, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > 128 * 1024:
        raise ValueError("Imported source evidence exceeds its size limit.")
    return json.loads(encoded)


def imported_state(name: str, brief: str, files: dict[str, str], proof: dict[str, Any]) -> dict[str, Any]:
    """Archive an already checked workspace and separately labelled renderings."""
    if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 100
            or not isinstance(brief, str) or not 1 <= len(brief.strip()) <= 4000):
        raise ValueError("Use a bounded name and brief for the imported app.")
    validate_files(files)
    copied_files = dict(files)
    checked = _import_proof(copied_files, proof)
    digest = source_hash(copied_files)
    state = {"schema_version": 1, "template": IMPORTED_TEMPLATE_ID,
             "generation_method": "agent_reproduction", "brief": brief,
             "import_proof": {"revision": 1, "bundle_sha256": digest, "evidence": checked},
             "revisions": [{"revision": 1, "created_at": utc_now().isoformat(),
                            "change": "Import verified analysis sources and an unverified browser viewer",
                            "sha256": digest, "files": copied_files}]}
    encode_state(state)
    return state


def revision_test_evidence(state: dict[str, Any], selected: dict[str, Any]) -> dict[str, Any] | None:
    """Evidence belongs only to the original immutable imported revision.

    Restoring identical bytes creates a new revision and intentionally does not
    inherit the tested label. A later execution may add a new explicit proof.
    """
    proof = state.get("import_proof")
    if (state.get("generation_method") != "agent_reproduction" or not isinstance(proof, dict)
            or proof.get("revision") != 1 or selected.get("revision") != 1):
        return None
    try:
        files = selected["files"]
        validate_files(files)
        digest = source_hash(files)
        if selected.get("sha256") != digest or proof.get("bundle_sha256") != digest:
            return None
        return {**_import_proof(files, proof["evidence"]), "revision": 1, "source_sha256": digest}
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError):
        return None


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
                "validation": "Source export; this edited revision has not been executed by the Medha API.",
                "files": {path: {"sha256": file_hash(content), "bytes": len(content.encode("utf-8"))}
                          for path, content in sorted(files.items())}}
    evidence = revision_test_evidence(state, selected)
    if evidence is not None:
        manifest["validation"] = (
            "The original analysis workspace passed its recorded checks. The generated report, plot and browser "
            "viewer were added after execution; browser interactions are unverified."
        )
        manifest["execution_status"] = "tests_passed"
        manifest["test_evidence"] = evidence
    elif state.get("generation_method") == "agent_reproduction":
        manifest["execution_status"] = "not_run"
        manifest["validation"] = "This revision has no applicable execution evidence. Imported proof does not transfer to edits or restores."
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
