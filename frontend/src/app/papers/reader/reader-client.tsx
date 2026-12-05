"use client";

import Link from "next/link";
import { useSearchParams, useRouter } from "next/navigation";
import { FormEvent, useEffect, useState } from "react";
import { api, apiBase } from "@/lib/api";
import styles from "../papers.module.css";

type Preview = {
  document: { id: string; filename: string; extension: string; size_bytes: number; sha256: string | null; source_url: string; license_label: string; original_available: boolean };
  text: string; page: number; total_pages: number; truncated: boolean; retrieved_at: string | null;
  page_count_exact: boolean; preview_method: string;
};

export default function Reader() {
  const params = useSearchParams();
  const router = useRouter();
  const projectId = params.get("project") || "";
  const documentId = params.get("document") || "";
  const page = Math.max(1, Number(params.get("page")) || 1);
  const chunk = Number(params.get("chunk"));
  const citationPath = Number.isSafeInteger(chunk) && chunk > 0
    ? `/api/projects/${encodeURIComponent(projectId)}/research/citations/${encodeURIComponent(documentId)}/${chunk}` : "";
  const [citation, setCitation] = useState<{ path: string; passage: string } | null>(null);
  const path = `/api/projects/${encodeURIComponent(projectId)}/documents/${encodeURIComponent(documentId)}`;
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState("");
  const [source, setSource] = useState("");
  const [license, setLicense] = useState("");
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    if (!projectId || !documentId) return;
    Promise.all([
      api<Preview>(`${path}/preview?page=${page}`, { signal: controller.signal }),
      citationPath ? api<{ passage: string }>(citationPath, { signal: controller.signal }) : Promise.resolve(null),
    ]).then(([value, cited]) => {
      if (controller.signal.aborted) return;
      setCitation(cited ? { path: citationPath, passage: cited.passage } : null);
      setPreview(value); setSource(value.document.source_url); setLicense(value.document.license_label); setError("");
    }).catch((failure) => {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : "Could not open this source.");
    });
    return () => controller.abort();
  }, [projectId, documentId, path, page, citationPath]);

  function changePage(nextPage: number) {
    const query = new URLSearchParams({ project: projectId, document: documentId, page: String(nextPage) });
    setPreview(null); router.replace(`/papers/reader?${query}`);
  }

  async function saveMetadata(event: FormEvent) {
    event.preventDefault(); setSaving(true); setSaved(false); setError("");
    try {
      await api(path + "/provenance", { method: "PATCH", body: JSON.stringify({ source_url: source, license_label: license }) });
      setSaved(true);
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Could not save provenance."); }
    finally { setSaving(false); }
  }

  return <main className={styles.shell}>
    <header className={styles.header}><Link href="/papers">← Research Lab</Link><span>PRIVATE SOURCE READER</span></header>
    <section className={styles.readerIntro}><p className={styles.eyebrow}>DOCUMENT / EVIDENCE</p><h1>{preview?.document.filename || "Source reader"}</h1><p className={styles.meta}>Read the source context, keep its provenance and return to the exact page.</p></section>
    {(!projectId || !documentId) && <p role="alert">Choose a source from the <Link href="/papers">Research Lab</Link> to open it.</p>}
    {error && <p role="alert" className={styles.error}>{error} <Link href="/">Sign in or check your workspace.</Link></p>}
    {!preview && !error && projectId && documentId && <p role="status">Loading the stored source…</p>}
    {preview && <div className={styles.readerColumns}>
      <section className={styles.panel} aria-label="Source page">
        <div className={styles.sectionHeading}>
          <span className={styles.badge}>{preview.document.extension === ".pdf" ? (
            preview.page_count_exact ? `PDF page ${preview.page} of ${preview.total_pages}` :
            preview.preview_method === "stored_page_passages" ? `Indexed PDF page ${preview.page}` : "Legacy text · page positions unavailable"
          ) : "Extracted source text"}</span>
          <div className={styles.actions}>
            <button disabled={preview.page <= 1} onClick={() => changePage(preview.page - 1)}>← Previous</button>
            <button disabled={preview.page >= preview.total_pages} onClick={() => changePage(preview.page + 1)}>Next →</button>
          </div>
        </div>
        {preview.document.original_available && <div className={styles.actions}>
          <a href={`${apiBase}${path}/original#page=${preview.page}`} target="_blank" rel="noopener noreferrer">Open original{preview.document.extension === ".pdf" ? ` at page ${preview.page}` : ""} ↗</a>
          <a href={`${apiBase}${path}/original?download=true`}>Download original ↓</a>
        </div>}
        {!preview.page_count_exact && <p className={styles.notice}>{preview.preview_method === "stored_page_passages"
          ? "The original PDF was not preserved by the earlier release. This preview contains stored passages for this page; the original page count is unknown. Re-upload the PDF for a complete reader."
          : "The earlier upload preserved document text without original page positions. Re-upload the PDF to inspect and cite exact pages."}</p>}
        {citation && citation.path === citationPath && <section aria-label="Cited passage"><h2>Cited passage {chunk}</h2><blockquote>{citation.passage}</blockquote></section>}
        <div className={styles.sourceText}>{preview.text || "This page has no extractable text. Open the original to inspect its contents."}</div>
        {preview.truncated && <p className={styles.notice}>This preview is limited to 40,000 characters. Download the original to read the complete source.</p>}
      </section>
      <aside className={styles.panel}>
        <h2>Source provenance</h2>
        <p className={styles.meta}>Original retained: {preview.document.original_available ? "Yes" : "Unavailable for legacy upload"}</p>
        <p className={styles.meta}>Preserved {preview.retrieved_at ? new Date(preview.retrieved_at).toLocaleString() : "before provenance tracking"} · {(preview.document.size_bytes / 1024).toFixed(1)} KB</p>
        <p className={styles.hash}>SHA-256<br />{preview.document.sha256 || "Not recorded. Re-upload to preserve a verified original."}</p>
        <form onSubmit={saveMetadata} className={styles.uploadForm}>
          <label htmlFor="source-location">Source URL</label><input id="source-location" type="url" maxLength={2000} value={source} onChange={(event) => { setSource(event.target.value); setSaved(false); }} placeholder="https://…" />
          <label htmlFor="source-license">Licence or usage rights</label><input id="source-license" maxLength={160} value={license} onChange={(event) => { setLicense(event.target.value); setSaved(false); }} placeholder="User supplied" />
          <button disabled={saving}>{saving ? "Saving…" : "Save provenance"}</button>
          {saved && <p role="status">Provenance saved. Existing report snapshots retain their original metadata.</p>}
        </form>
        <p className={styles.notice}>A licence label records your information; it does not grant training rights. This source is excluded from model training.</p>
        <p className={styles.meta}>PDF text extraction may omit layout, figures or equations. Verify those against the original file before using them as evidence.</p>
      </aside>
    </div>}
  </main>;
}
