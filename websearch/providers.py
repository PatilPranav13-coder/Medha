"""Standard-library search provider adapters and fallback ordering."""
from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

USER_AGENT = "NivaruAI/0.1 (+https://github.com/PatilPranav13-coder/Medha)"
MAX_PROVIDER_RESPONSE = 2 * 1024 * 1024


class SearchProviderError(RuntimeError):
    """A provider returned no usable response; the chain may try another provider."""


class _NoProviderRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Provider endpoints are operator configured. Keep both query and credentials on that endpoint.
        return None


_provider_open = urllib.request.build_opener(_NoProviderRedirect()).open


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    provider: str
    matched_topic: str = ""


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, timeout: float) -> list[SearchResult]: ...


def _fetch_json(
    url: str,
    timeout: float,
    headers: dict[str, str] | None = None,
    opener: Callable[..., object] = _provider_open,
) -> dict:
    request_headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    request_headers.update(headers or {})
    request = urllib.request.Request(url, headers=request_headers, method="GET")
    try:
        response = opener(request, timeout=timeout)
        with response:
            raw = response.read(MAX_PROVIDER_RESPONSE + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SearchProviderError("Search provider could not be reached.") from exc
    if len(raw) > MAX_PROVIDER_RESPONSE:
        raise SearchProviderError("Search provider response exceeded the size limit.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SearchProviderError("Search provider returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise SearchProviderError("Search provider returned an unexpected response.")
    return data


def public_source_host(url: object) -> str:
    """Check a display link without DNS. The fetcher separately validates every resolved address."""
    if not isinstance(url, str) or len(url) > 2048 or re.search(r"[\s\x00-\x1f\x7f\\]", url):
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.port == 0
                or parsed.username is not None or parsed.password is not None):
            return ""
        host = parsed.hostname.encode("idna").decode("ascii").lower().removesuffix(".")
    except ValueError:
        return ""
    if "%" in host:
        return ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Browsers interpret shortened, octal and hexadecimal IPv4 forms as
        # numbers. Reject numeric endings that were not canonical IP literals.
        labels = host.split(".")
        if (len(labels) < 2 or len(host) > 253 or host.endswith((".localhost", ".local", ".localdomain"))
                or re.fullmatch(r"[0-9]+|0x[0-9a-f]*", labels[-1])
                or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)):
            return ""
        return host
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return host if address.is_global and not address.is_multicast else ""


def _clean_result(title: object, url: object, snippet: object, provider: str) -> SearchResult | None:
    if not isinstance(url, str) or not public_source_host(url):
        return None
    from websearch.ranking import extract_html

    snippet_text, _ = extract_html(html.unescape(str(snippet or "")))
    return SearchResult(
        title=" ".join(html.unescape(str(title or "Untitled result")).split())[:300],
        url=url,
        snippet=" ".join(snippet_text.split())[:1200],
        provider=provider,
    )


class BraveSearchProvider:
    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str | None, opener: Callable[..., object] = _provider_open) -> None:
        self.api_key = api_key
        self.opener = opener

    def search(self, query: str, timeout: float) -> list[SearchResult]:
        if not self.api_key:
            raise SearchProviderError("Brave Search is not configured.")
        if not query.strip() or len(query) > 600:
            raise SearchProviderError("Search query is empty or too long.")
        url = self.endpoint + "?" + urllib.parse.urlencode({"q": query, "count": 8})
        data = _fetch_json(
            url, timeout,
            {"X-Subscription-Token": self.api_key},
            self.opener,
        )
        web = data.get("web", {})
        rows = web.get("results", []) if isinstance(web, dict) else []
        if not isinstance(rows, list):
            return []
        return [result for row in rows if isinstance(row, dict) if (result := _clean_result(
            row.get("title"), row.get("url"), row.get("description"), self.name
        )) is not None]


class SearXNGProvider:
    name = "searxng"

    def __init__(self, base_url: str | None, opener: Callable[..., object] = _provider_open) -> None:
        self.base_url = base_url
        self.opener = opener

    def search(self, query: str, timeout: float) -> list[SearchResult]:
        if not self.base_url:
            raise SearchProviderError("SearXNG is not configured.")
        if not query.strip() or len(query) > 600:
            raise SearchProviderError("Search query is empty or too long.")
        base = urllib.parse.urlsplit(self.base_url)
        if base.scheme not in {"http", "https"} or not base.hostname:
            raise SearchProviderError("MEDHA_SEARXNG_URL must be an http or https URL.")
        endpoint = self.base_url.rstrip("/")
        if not urllib.parse.urlsplit(endpoint).path.rstrip("/").endswith("/search"):
            endpoint += "/search"
        separator = "&" if "?" in endpoint else "?"
        url = endpoint + separator + urllib.parse.urlencode({"q": query, "format": "json"})
        data = _fetch_json(url, timeout, opener=self.opener)
        rows = data.get("results", [])
        if not isinstance(rows, list):
            return []
        return [result for row in rows if isinstance(row, dict) if (result := _clean_result(
            row.get("title"), row.get("url"), row.get("content"), self.name
        )) is not None]


_QUESTION_WORDS = frozenset(
    "a an the is are was were do does did how why which what where when who in on at to of for from by with "
    "and or if as during between about its their our my your it i describe describes explain typically "
    "use uses used using cause causes make makes perform determine physical quantity purpose role function".split()
)


def _title_candidates(query: str) -> list[str]:
    # Probe short phrases from the question in one MediaWiki request. For instance,
    # a named instrument can have its own article even when full-text search ranks
    # pages which merely mention it higher. Keep normal search for unmatched terms.
    words = re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*", query.replace("’", "'"))
    candidates: list[str] = []
    for width in range(min(5, len(words)), 0, -1):
        for start in range(len(words) - width + 1):
            phrase = words[start:start + width]
            if any(word.casefold() in _QUESTION_WORDS for word in phrase):
                continue
            term = " ".join(phrase)
            if len(term) > 2 and term not in candidates:
                candidates.append(term)
                if len(candidates) == 20:
                    return candidates
    return candidates


class WikipediaSearchProvider:
    """Public Wikipedia API is always retained as the final no-key fallback."""

    name = "wikipedia"
    endpoint = "https://en.wikipedia.org/w/api.php"

    def __init__(self, opener: Callable[..., object] = _provider_open) -> None:
        self.opener = opener

    def search(self, query: str, timeout: float) -> list[SearchResult]:
        if not query.strip() or len(query) > 600:
            raise SearchProviderError("Search query is empty or too long.")
        params = {
            "action": "query", "list": "search", "srsearch": query,
            "format": "json", "utf8": "1", "srlimit": "8",
        }
        candidates = _title_candidates(query)
        if candidates:
            params.update({"titles": "|".join(candidates), "redirects": "1", "prop": "extracts|pageprops",
                           "ppprop": "disambiguation", "exintro": "1", "explaintext": "1", "exchars": "1100",
                           "exlimit": "20"})
        url = self.endpoint + "?" + urllib.parse.urlencode(params)
        data = _fetch_json(url, timeout, opener=self.opener)
        query_result = data.get("query", {})
        if not isinstance(query_result, dict):
            return []
        rows = query_result.get("search", [])
        aliases = query_result.get("redirects")
        redirects = {r["to"].casefold(): r["from"] for r in (aliases if isinstance(aliases, list) else []) if isinstance(r, dict)
                     and isinstance(r.get("to"), str) and isinstance(r.get("from"), str)}
        requested = {c.casefold(): c for c in candidates}
        pages = query_result.get("pages", {})
        results: list[SearchResult] = []
        for page in pages.values() if isinstance(pages, dict) else ():
            if not isinstance(page, dict) or page.get("ns") != 0 or "missing" in page:
                continue
            properties = page.get("pageprops", {})
            if not isinstance(properties, dict) or "disambiguation" in properties:
                continue
            title, extract = page.get("title"), page.get("extract")
            if not isinstance(title, str) or not isinstance(extract, str) or not extract.strip():
                continue
            alias = redirects.get(title.casefold(), title)
            topic = requested.get(alias.casefold()) or requested.get(title.casefold())
            if topic:
                path = urllib.parse.quote(title.replace(" ", "_"), safe="()_,-")
                results.append(SearchResult(title, "https://en.wikipedia.org/wiki/" + path,
                                            " ".join(extract.split())[:1200], self.name, topic))
        # Substrings of a longer named subject tend to be incidental matches
        # (e.g. a person's surname inside the name of a scientific law).
        topics = {item.matched_topic.casefold() for item in results}
        complete_topics = {topic for topic in topics if not any(
            topic != other and f" {topic} " in f" {other} " for other in topics
        )}
        results = [item for item in results if item.matched_topic.casefold() in complete_topics]
        results.sort(key=lambda item: candidates.index(item.matched_topic))
        results = results[:5]
        seen = {item.title for item in results}
        for row in rows if isinstance(rows, list) else ():
            if not isinstance(row, dict):
                continue
            title = str(row.get("title", ""))
            page = urllib.parse.quote(title.replace(" ", "_"), safe="()_,-")
            result = _clean_result(title, "https://en.wikipedia.org/wiki/" + page, row.get("snippet"), self.name)
            if result is not None and title not in seen:
                results.append(result)
                seen.add(title)
        return results


class SearchProviderChain:
    def __init__(self, providers: Sequence[SearchProvider], max_results: int = 8) -> None:
        self.providers = list(providers)
        self.max_results = max_results

    def search(self, query: str, timeout: float = 4.0) -> list[SearchResult]:
        errors: list[str] = []
        for provider in self.providers:
            try:
                results = provider.search(query, timeout)
            except SearchProviderError:
                errors.append(provider.name)
                continue
            if results:
                # Keep the first useful provider's results; duplicate ranking is handled later.
                return results[:self.max_results]
        if errors:
            raise SearchProviderError("All configured search providers failed or returned no results.")
        return []


def build_provider_chain(
    brave_api_key: str | None = None,
    searxng_url: str | None = None,
    override: str | None = None,
    opener: Callable[..., object] = _provider_open,
) -> SearchProviderChain:
    """Order configured providers by override and always keep Wikipedia last."""
    providers: dict[str, SearchProvider] = {
        "brave": BraveSearchProvider(brave_api_key, opener),
        "searxng": SearXNGProvider(searxng_url, opener),
        "wikipedia": WikipediaSearchProvider(opener),
    }
    selected = (override or "auto").strip().lower()
    if selected not in {"auto", *providers.keys()}:
        raise ValueError("MEDHA_SEARCH_PROVIDER must be auto, brave, searxng, or wikipedia.")
    if selected == "auto":
        order = [name for name, configured in (("brave", brave_api_key), ("searxng", searxng_url)) if configured]
        order.append("wikipedia")
    else:
        order = [selected] + [name for name in ("brave", "searxng", "wikipedia") if name != selected]
    return SearchProviderChain([providers[name] for name in order])


def provider_chain_from_env() -> SearchProviderChain:
    return build_provider_chain(
        brave_api_key=os.getenv("BRAVE_API_KEY"),
        searxng_url=os.getenv("MEDHA_SEARXNG_URL"),
        override=os.getenv("MEDHA_SEARCH_PROVIDER"),
    )
