import assert from "node:assert/strict";
import test from "node:test";
import {
  catalogueLink, catalogueRequest, providerName, publicationDates, publicationKind,
} from "../src/lib/source-provenance.ts";

test("queries only include PubMed for an explicit request", () => {
  assert.deepEqual(catalogueRequest("  microscopy  "), { query: "microscopy" });
  assert.deepEqual(catalogueRequest("microscopy", true), { query: "microscopy", pubmed: true });
  assert.deepEqual(catalogueRequest("optics", false), { query: "optics" });
});

test("the catalogue distinguishes types without inferring them from the provider", () => {
  assert.equal(providerName("pubmed"), "PubMed");
  assert.equal(providerName("arxiv"), "arXiv");
  assert.equal(providerName("semantic_scholar"), "Semantic Scholar");
  assert.equal(providerName("constructor"), "Catalogue");
  assert.equal(publicationKind("original"), "Original research");
  assert.equal(publicationKind("review"), "Review");
  assert.equal(publicationKind("preprint"), "Preprint");
  assert.equal(publicationKind("commentary"), "Commentary");
  assert.match(publicationKind("withdrawn"), /withdrawal/);
  assert.match(publicationKind("conflicting"), /disagree/);
  assert.equal(publicationKind(), "Type unconfirmed");
  assert.equal(publicationKind("peer-reviewed"), "Type unconfirmed");
});

test("legacy and partial dates preserve source precision and the UTC retrieval day", () => {
  assert.equal(publicationDates({ year: 2022 }), "Published 2022");
  assert.equal(publicationDates({ published: "2024-02", year: "2024" }), "Published 2024-02");
  assert.equal(publicationDates({ published: "2024-02-29", retrieved_at: "2026-12-01T00:01:03+00:00" }),
    "Published 2024-02-29 · Retrieved 2026-12-01");
  assert.equal(publicationDates({ retrieved_at: null }), "Publication date unknown");
  assert.equal(publicationDates({ published: "2023-02-29", retrieved_at: "2026-13-02" }), "Publication date unknown");
  assert.equal(publicationDates({ year: 2024, publication_date_conflict: true }), "Publication dates disagree");
});

test("PubMed links must point to the expected record on the canonical host", () => {
  const url = "https://pubmed.ncbi.nlm.nih.gov/123456/";
  assert.equal(catalogueLink(url, "pubmed"), url);
  assert.equal(catalogueLink(url, "pubmed", "123456"), url);
  assert.equal(catalogueLink(url, "pubmed", "654321"), null);
  for (const target of [url + "?redirect", url.replace(".gov/", ".gov.example/"), url.replace("123456", "x"),
    url.replace("https", "http"), "https://example.org/123456/"]) {
    assert.equal(catalogueLink(target, "pubmed"), null);
  }
});

test("untrusted catalogue links can only use HTTPS without credentials", () => {
  assert.equal(catalogueLink("https://doi.org/10.1234/work", "crossref"), "https://doi.org/10.1234/work");
  for (const target of ["javascript:alert(1)", "//example.org/", "https://account@example.org", "https://",
    "https://example.org\\@example.org", "http://example.org", "https://example.org/\n"]) {
    assert.equal(catalogueLink(target, "openalex"), null);
  }
});
