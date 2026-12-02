"""Trusted, content-addressed publisher selections for the bounded local pilot."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .core import SCHEMA_ROOT

ROOT = SCHEMA_ROOT.parents[2]
CONFIG = ROOT / "datasets/data_pool_v1/config.json"
CATALOG = ROOT / "datasets/deeptech_books_v0_1/catalog.csv"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


class Paragraphs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.current: list[str] | None = None
        self.paragraphs: list[str] = []
        self.licenses: set[str] = set()

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.current = []
        if tag == "a":
            link = dict(attrs).get("href") or ""
            if "creativecommons.org/licenses/" in link:
                self.licenses.add(link.rstrip("/") + "/")

    def handle_endtag(self, tag):
        if tag == "p" and self.current is not None:
            self.paragraphs.append(" ".join("".join(self.current).split()))
            self.current = None

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)


def catalog() -> dict:
    with CATALOG.open() as stream:
        return {row["record_id"]: row for row in csv.DictReader(stream)}


def admission(source: dict, books: dict) -> dict:
    book = books[source["book"]]
    if book["rights_status"] != "approved" or book["license"] != "CC BY 4.0":
        raise PermissionError("catalogue_rights")
    if not re.fullmatch("[0-9a-f]{64}", source["sha256"]) or not source["credit"].strip():
        raise ValueError("immutable_selection_and_credit_required")
    target = urlsplit(source["url"])
    if target.scheme != "https" or target.netloc not in {"eng.libretexts.org", "phys.libretexts.org"}:
        raise ValueError("publisher_origin_required")
    trusted = json.loads((CONFIG.parent / "reviewed_passages.json").read_bytes()).get(source["sha256"], {})
    if any(trusted.get(k) != source.get(k) for k in ("book", "url", "sha256", "credit", "domain", "split")):
        raise PermissionError("unreviewed passage or attribution")
    return book


class PublisherRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        original = urlsplit(request.full_url)
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc != original.netloc:
            raise PermissionError("publisher_redirect")
        return super().redirect_request(request, fp, code, message, headers, newurl)


def acquire(source: dict, books: dict, limit: int, deadline: float) -> tuple[str, int]:
    admission(source, books)
    timeout = min(15, deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError("acquisition_deadline")
    with build_opener(PublisherRedirect()).open(source["url"], timeout=timeout) as response:
        if urlsplit(response.geturl()).netloc != urlsplit(source["url"]).netloc:
            raise ValueError("publisher_redirect")
        data = response.read(limit + 1)
    if len(data) > limit or time.monotonic() > deadline:
        raise ValueError("source_budget")
    page = Paragraphs()
    page.feed(data.decode("utf-8"))
    if LICENSE not in page.licenses:
        raise PermissionError("page_license_changed")
    for text in page.paragraphs:
        if digest(text.encode()) == source["sha256"]:
            return text, len(data)
    raise ValueError("publisher_passage_changed")
