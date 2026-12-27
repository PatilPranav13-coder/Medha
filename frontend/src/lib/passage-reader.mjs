const root = "/papers/reader?";
const recordId = /^[a-zA-Z0-9_-]{1,36}$/;
const sha256 = /^[a-f0-9]{64}$/i;

function position(value, maximum) {
  return /^[1-9]\d*$/.test(value) && Number(value) <= maximum;
}

/** Only direct document links can default to page one. Never downgrade a broken citation. */
export function readerLocation(params) {
  for (const key of params.keys()) {
    if (!["project", "document", "page", "chunk", "sha256"].includes(key) || params.getAll(key).length !== 1) return null;
  }
  const project = params.get("project");
  const document = params.get("document");
  const chunk = params.get("chunk");
  const page = params.get("page") ?? (chunk === null ? "1" : null);
  const hash = params.get("sha256");
  if (!project || !recordId.test(project) || !document || !recordId.test(document)
    || !position(page, 150) || (chunk !== null && !position(chunk, 1_000_000))
    || (hash !== null && (!chunk || !sha256.test(hash)))) return null;
  return { project, document, page: Number(page), chunk: chunk === null ? null : Number(chunk), sha256: hash?.toLowerCase() ?? null };
}

function citationPath({ project, document, chunk }) {
  return "/api/projects/" + project + "/research/citations/" + document + "/" + chunk;
}

export function documentPath({ project, document }) {
  return "/api/projects/" + project + "/documents/" + document;
}

/** Chat snapshots keep their original reader_path. Bind the hash only in the UI. */
export function withPassageHash(readerPath, hash, citationUrl) {
  if (typeof readerPath !== "string" || !readerPath.startsWith(root)) return null;
  const params = new URLSearchParams(readerPath.slice(root.length));
  const target = readerLocation(params);
  if (!target?.chunk || (citationUrl !== undefined && citationUrl !== citationPath(target))) return null;
  if (hash != null) {
    if (typeof hash !== "string" || !sha256.test(hash) || (target.sha256 && target.sha256 !== hash.toLowerCase())) return null;
    params.set("sha256", hash.toLowerCase());
  }
  return root + params;
}

async function digest(text) {
  if (!globalThis.crypto?.subtle) throw new Error("Passage verification requires a secure browser connection.");
  const bytes = await globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(bytes), byte => byte.toString(16).padStart(2, "0")).join("");
}

async function passageLink(project, item, expectedDocument) {
  const page = item.page === null ? 1 : item.page;
  if (typeof project !== "string" || typeof item.document_id !== "string"
    || (item.project_id !== undefined && item.project_id !== project)
    || (expectedDocument !== undefined && item.document_id !== expectedDocument)
    || !Number.isSafeInteger(page) || !Number.isSafeInteger(item.chunk)
    || typeof item.passage !== "string" || !item.passage.trim()) return null;

  // Reports already have a digest, including older snapshots whose reader_path only named a page.
  // Never replace the saved digest with one computed from potentially changed text.
  let hash = item.passage_sha256;
  if (hash === undefined) {
    if (!globalThis.crypto?.subtle) return null;
    hash = await digest(item.passage);
  }
  if (typeof hash !== "string") return null;
  const path = root + new URLSearchParams({
    project, document: item.document_id, page: String(page), chunk: String(item.chunk),
  });
  return withPassageHash(path, hash, item.citation_path);
}

export async function linkPassages(project, passages, expectedDocument) {
  return Promise.all(passages.map(async item => ({
    ...item, reader_path: await passageLink(project, item, expectedDocument),
  })));
}

/** A citation may fall entirely beyond the truncated page preview. Check its own full UTF-8 text. */
export async function verifyReaderPassage(target, preview, cited) {
  if (preview?.document?.id !== target.document || preview.page !== target.page
    || (preview.total_pages !== undefined && (!Number.isSafeInteger(preview.total_pages) || preview.total_pages < target.page))
    || (preview.project_id !== undefined && preview.project_id !== target.project)
    || (preview.document.project_id !== undefined && preview.document.project_id !== target.project)) {
    throw new Error("The preview does not match the requested document and page.");
  }
  if (target.chunk === null) return null;
  const paginated = preview.document.extension === ".pdf" && preview.preview_method !== "legacy_document_text";
  if (!cited || cited.document_id !== target.document || cited.chunk !== target.chunk
    || (cited.project_id !== undefined && cited.project_id !== target.project)
    || (cited.page === null && !paginated ? 1 : cited.page) !== target.page
    || typeof cited.passage !== "string" || !cited.passage.trim()) {
    throw new Error("The cited passage is unavailable at this document, page and passage number.");
  }
  if (target.sha256 && await digest(cited.passage) !== target.sha256) {
    throw new Error("The current passage differs from the saved citation. Return to the saved excerpt to review it.");
  }
  return cited.passage;
}

/** Only expose the preview and quote together, after both scoped requests have passed validation. */
export async function loadReaderPage(target, request, signal) {
  try {
    const [preview, cited] = await Promise.all([
      request(documentPath(target) + "/preview?page=" + target.page, { signal }),
      target.chunk === null ? null : request(citationPath(target), { signal }),
    ]);
    return { preview, passage: await verifyReaderPassage(target, preview, cited) };
  } catch (failure) {
    if (failure?.status === 404) throw new Error("This source, page or passage is no longer available in this project.");
    throw failure;
  }
}
