import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import {
  linkPassages, loadReaderPage, readerLocation, verifyReaderPassage, withPassageHash,
} from "../src/lib/passage-reader.mjs";

const documentLink = "/papers/reader?project=pr_1&document=doc-2";
const oldLink = documentLink + "&page=4&chunk=19";
const endpoint = "/api/projects/pr_1/research/citations/doc-2/19";
const text = "  Δe\u0301  🌐\r\nline two\t ";
const hash = createHash("sha256").update(text, "utf8").digest("hex");
const fullLink = oldLink + "&sha256=" + hash;
const preview = {
  document: { id: "doc-2", extension: ".pdf" }, page: 4, total_pages: 8,
  text: "x".repeat(40_000), truncated: true, preview_method: "original_page_text",
};
const passage = { document_id: "doc-2", page: 4, chunk: 19, passage: text };
const parse = url => readerLocation(new URL(url, "https://reader.invalid").searchParams);
const target = parse(fullLink);

test("direct document links default to page one and never fetch a citation", async () => {
  const first = parse(documentLink);
  assert.deepEqual(first, { project: "pr_1", document: "doc-2", page: 1, chunk: null, sha256: null });
  const result = await loadReaderPage(first, async path => {
    assert.equal(path, "/api/projects/pr_1/documents/doc-2/preview?page=1");
    return { ...preview, page: 1 };
  });
  assert.equal(result.passage, null);
  assert.equal(parse(documentLink + "&page=150").page, 150);
  assert.equal(parse(documentLink + "&page=1&chunk=1000000").chunk, 1_000_000);
  assert.equal(await verifyReaderPassage(parse(oldLink), preview, passage), text);
});

test("invalid, repeated and missing citation fields cannot fall back to a different page", () => {
  for (const suffix of ["&chunk=1", "&page=1&sha256=" + hash, "&page=151", "&page=1&chunk=1000001",
    "&page=1&chunk=1&sha256=", "&page=1&chunk=1&sha256=" + hash.slice(1)]) {
    assert.equal(parse(documentLink + suffix), null, suffix);
  }
  for (const key of ["project", "document", "page", "chunk", "sha256", "extra"]) {
    assert.equal(parse(fullLink + "&" + key + "=1"), null, key);
  }
  for (const value of ["", "-1", "0", "01", "1.5", "1e1", "1%20", "NaN", "Infinity", "9007199254740992"]) {
    assert.equal(parse(documentLink + "&page=" + value + "&chunk=1"), null, value);
    assert.equal(parse(documentLink + "&page=1&chunk=" + value), null, value);
  }
  for (const id of ["", ".", "..", "a%2Fb", "a%5Cb", "%23fragment", "invalid%00", "x".repeat(37)]) {
    assert.equal(parse(fullLink.replace("pr_1", id)), null, id);
    assert.equal(parse(fullLink.replace("doc-2", id)), null, id);
  }
});

test("a chat source must name the same local project, document and passage as its API citation", () => {
  assert.equal(withPassageHash(oldLink, hash.toUpperCase(), endpoint), fullLink);
  assert.equal(withPassageHash(fullLink, hash, endpoint), fullLink);
  assert.equal(withPassageHash(oldLink, null, endpoint), oldLink);
  for (const url of [endpoint.replace("pr_1", "other"), endpoint.replace("doc-2", "doc-1"),
    endpoint.replace("19", "18"), "https://other.invalid" + endpoint, endpoint + "?chunk=19"]) {
    assert.equal(withPassageHash(oldLink, hash, url), null);
  }
  for (const path of [undefined, documentLink, "//other.invalid" + oldLink, "https://other.invalid" + oldLink,
    "/papers/reader?project=pr_1&document=doc-2&chunk=19", oldLink + "&page=4", oldLink + "#fragment"]) {
    assert.equal(withPassageHash(path, hash, endpoint), null);
  }
  for (const badHash of ["", "a".repeat(63), "z".repeat(64), hash + "0", 42, [hash], "a".repeat(64)]) {
    assert.equal(withPassageHash(fullLink, badHash), null);
  }
});

test("search and comparison links hash every UTF-8 byte and preserve passage order", async () => {
  const other = { ...passage, passage: text.trim(), chunk: 20 };
  for (const document of [undefined, "doc-2"]) {
    const [first, second] = await linkPassages("pr_1", [passage, other], document);
    assert.deepEqual(first, { ...passage, reader_path: fullLink });
    assert.equal(parse(second.reader_path).chunk, 20);
    assert.equal(parse(second.reader_path).sha256, createHash("sha256").update(other.passage).digest("hex"));
    assert.notEqual(parse(second.reader_path).sha256, hash);
    assert.equal(passage.reader_path, undefined);
  }
});

test("saved reports retain their original digest and get a full link even for a legacy page URL", async t => {
  const digest = t.mock.method(globalThis.crypto.subtle, "digest");
  const saved = { ...passage, passage_sha256: hash, citation_path: endpoint, citation: "S1" };
  for (const path of [documentLink + "&page=4", fullLink]) {
    const [linked] = await linkPassages("pr_1", [{ ...saved, reader_path: path }]);
    assert.deepEqual(linked, { ...saved, reader_path: fullLink });
  }
  assert.equal(digest.mock.callCount(), 0);
});

test("invalid report data, project mismatches and cross-document comparison results have no link", async () => {
  const bad = [{ project_id: "other" }, { document_id: "../elsewhere" }, { chunk: "19" }, { chunk: 0 },
    { page: 0 }, { page: undefined }, { page: 151 }, { passage: " " }, { passage_sha256: "invalid" },
    { passage_sha256: null }, { citation_path: endpoint.replace("pr_1", "other") }];
  const rows = await linkPassages("pr_1", bad.map(item => ({ ...passage, ...item, reader_path: fullLink })));
  for (const row of rows) assert.equal(row.reader_path, null);
  const [mismatch] = await linkPassages("pr_1", [passage], "other");
  assert.equal(mismatch.reader_path, null);
});

test("the exact scoped quote can be outside the truncated preview", async () => {
  const { signal } = new AbortController();
  const paths = [];
  const result = await loadReaderPage(target, async (path, init) => {
    assert.equal(init.signal, signal);
    paths.push(path);
    return path === endpoint ? passage : preview;
  }, signal);
  assert.deepEqual(paths, ["/api/projects/pr_1/documents/doc-2/preview?page=4", endpoint]);
  assert.equal(result.passage, text);
  assert.equal(result.preview, preview);
  assert.equal(preview.text.includes(text), false);
});

test("stale bytes, a missing source and an unrelated request failure remain distinct", async () => {
  for (const changed of [text.trim(), text.normalize("NFC"), text.replace(/\r\n/, "\n"), text + "!"]) {
    await assert.rejects(loadReaderPage(target, async path => path === endpoint
      ? { ...passage, passage: changed } : preview), /differs from the saved citation/);
  }
  for (const missingCitation of [true, false]) {
    await assert.rejects(loadReaderPage(target, async path => {
      if ((path === endpoint) === missingCitation) throw Object.assign(new Error("Missing"), { status: 404 });
      return path === endpoint ? passage : preview;
    }), /no longer available/);
  }
  const failed = Object.assign(new Error("Please sign in"), { status: 401 });
  await assert.rejects(loadReaderPage(target, async () => { throw failed; }), error => error === failed);
});

test("preview and citation responses must agree with every scoped position", async () => {
  for (const patch of [{ document: { id: "other" } }, { page: 5 }, { page: undefined }, { page: "4" },
    { project_id: "other" }, { document: { id: "doc-2", project_id: "other" } }, { total_pages: 3 }]) {
    await assert.rejects(verifyReaderPassage(target, { ...preview, ...patch }, passage), /preview does not match/);
  }
  for (const patch of [{ document_id: "other" }, { chunk: 18 }, { chunk: "19" }, { page: 3 },
    { page: undefined }, { page: null }, { page: "4" }, { project_id: "other" }, { passage: " " }]) {
    await assert.rejects(verifyReaderPassage(target, preview, { ...passage, ...patch }), /passage is unavailable/);
  }
  await assert.rejects(verifyReaderPassage(target, preview, null), /passage is unavailable/);
});

test("unpaginated text uses page one while page-aware PDFs require a real page number", async () => {
  const unpaginated = { ...passage, page: null };
  const [linked] = await linkPassages("pr_1", [unpaginated]);
  const first = parse(linked.reader_path);
  assert.equal(first.page, 1);
  const pdf = { ...preview, page: 1 };
  const plain = { ...pdf, document: { id: "doc-2", extension: ".txt" }, preview_method: "stored_document_text" };
  assert.equal(await verifyReaderPassage(first, plain, unpaginated), text);
  assert.equal(await verifyReaderPassage(first, { ...pdf, preview_method: "legacy_document_text" }, unpaginated), text);
  await assert.rejects(verifyReaderPassage(first, pdf, unpaginated), /passage is unavailable/);
  await assert.rejects(verifyReaderPassage(first, plain, { ...passage, page: undefined }), /passage is unavailable/);
  await assert.rejects(verifyReaderPassage(target, { ...plain, page: 4 }, unpaginated), /passage is unavailable/);
});

test("without Web Crypto, saved hashes survive and the reader never claims verification", async t => {
  t.mock.getter(globalThis, "crypto", () => undefined);
  const [search, report] = await linkPassages("pr_1", [passage, { ...passage, passage_sha256: hash }]);
  assert.equal(search.reader_path, null);
  assert.equal(search.passage, text);
  assert.equal(report.reader_path, fullLink);
  await assert.rejects(verifyReaderPassage(target, preview, passage), /secure browser connection/);
  assert.equal(await verifyReaderPassage(parse(oldLink), preview, passage), text);
});
