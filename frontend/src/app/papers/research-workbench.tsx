"use client";

import Link from "next/link";
import { supportedFiles } from "../library/types";
import { FormEvent, useEffect, useRef, useState } from "react";
import { api, apiBase, DocumentFile } from "@/lib/api";
import { linkPassages, type PassageSnapshot } from "@/lib/passage-reader.mjs";
import styles from "./papers.module.css";

type StoredDocument = DocumentFile & { sha256?: string; original_available?: boolean; source_url?: string; license_label?: string };
type Passage = PassageSnapshot & { filename: string; score: number; reader_path?: string | null };
type SearchResult = { method: string; fallback_reason: string | null; passages: Passage[]; indexed_passages: number; semantic_passages: number };
type ReportSummary = { id: string; name: string; created_at: string };
type Evidence = Passage & { citation: string; source_sha256: string | null; passage_sha256: string };
type Report = {
  id: string; query: string; created_at: string; summary: string; status: string; report_sha256: string;
  evidence: Evidence[]; limitations: string[]; next_steps: string[]; retrieval: SearchResult;
};

const messageFor = (error: unknown) => error instanceof Error ? error.message : "Could not complete this action.";
const readerLink = (projectId: string, docId: string, page = 1) =>
  `/papers/reader?project=${encodeURIComponent(projectId)}&document=${encodeURIComponent(docId)}&page=${page}`;

export function ResearchWorkbench({ projectId, onDocumentsChanged }: {
  projectId: string; onDocumentsChanged: () => void;
}) {
  const path = `/api/projects/${encodeURIComponent(projectId)}`;
  const [documents, setDocuments] = useState<StoredDocument[]>([]);
  const [reports, setReports] = useState<ReportSummary[]>([]);
  const [report, setReport] = useState<Report | null>(null);
  const [query, setQuery] = useState("");
  const [semantic, setSemantic] = useState(false);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [uploadError, setUploadError] = useState("");
  const [researchError, setResearchError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [busy, setBusy] = useState("");
  const [source, setSource] = useState("");
  const [license, setLicense] = useState("");
  const form = useRef<HTMLFormElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    api<StoredDocument[]>(path + "/documents", { signal: controller.signal }).then(setDocuments).catch((error) => {
      if (!controller.signal.aborted) setUploadError(messageFor(error));
    });
    api<ReportSummary[]>(path + "/research/reports", { signal: controller.signal }).then(setReports).catch((error) => {
      if (!controller.signal.aborted) setResearchError(messageFor(error));
    });
    return () => controller.abort();
  }, [path]);

  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (uploading) return;
    const data = new FormData(event.currentTarget);
    const file = data.get("file");
    if (!(file instanceof File) || !file.size) return;
    setUploading(true); setUploadError("");
    try {
      const document = await api<StoredDocument>(path + "/documents", { method: "POST", body: data });
      setDocuments((items) => [document, ...items]);
      form.current?.reset(); setSource(""); setLicense("");
      onDocumentsChanged();
    } catch (error) { setUploadError(messageFor(error)); }
    finally { setUploading(false); }
  }

  async function remove(document: StoredDocument) {
    if (!window.confirm(`Delete ${document.filename} and its private original from this project? Existing report snapshots remain.`)) return;
    setUploadError("");
    try {
      await api<void>(`${path}/documents/${encodeURIComponent(document.id)}`, { method: "DELETE" });
      setDocuments((items) => items.filter((item) => item.id !== document.id));
      setResult(null); onDocumentsChanged();
    } catch (error) { setUploadError(messageFor(error)); }
  }

  async function investigate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || query.trim().length < 2) return;
    setBusy("search"); setResearchError(""); setResult(null);
    try {
      const value = await api<SearchResult>(path + "/research/search", {
        method: "POST", body: JSON.stringify({ query: query.trim(), use_semantic: semantic }),
      });
      setResult({ ...value, passages: await linkPassages(projectId, value.passages) });
    } catch (error) { setResearchError(messageFor(error)); }
    finally { setBusy(""); }
  }

  async function buildReport() {
    if (busy || query.trim().length < 2) return;
    setBusy("report"); setResearchError("");
    try {
      const value = await api<Report>(path + "/research/reports", {
        method: "POST", body: JSON.stringify({ query: query.trim(), use_semantic: semantic }),
      });
      await showReport(value);
      setReports((items) => [{ id: value.id, name: value.query, created_at: value.created_at }, ...items]);
    } catch (error) { setResearchError(messageFor(error)); }
    finally { setBusy(""); }
  }

  async function showReport(value: Report) {
    setReport({ ...value, evidence: await linkPassages(projectId, value.evidence) });
  }

  async function openReport(id: string) {
    if (!id) { setReport(null); return; }
    setBusy("open"); setResearchError("");
    try { await showReport(await api<Report>(`${path}/research/reports/${encodeURIComponent(id)}`)); }
    catch (error) { setResearchError(messageFor(error)); }
    finally { setBusy(""); }
  }

  return <section className={`${styles.panel} ${styles.workbench}`} aria-labelledby="research-workbench">
    <div className={styles.sectionHeading}>
      <div><p className={styles.eyebrow}>PRIVATE PROJECT EVIDENCE</p><h2 id="research-workbench">From sources to a reviewable report</h2></div>
      <span className={styles.badge}>No model required</span>
    </div>
    <div className={styles.workbenchColumns}>
      <section aria-labelledby="original-documents">
        <h3 id="original-documents">01 / Source library</h3>
        <p className={styles.meta}>Keep original files, page references and provenance together. Uploaded research is excluded from model training.</p>
        <form ref={form} onSubmit={upload} className={styles.uploadForm}>
          <label htmlFor="original-file">Image, Word, PDF, text, code or CSV</label>
          <input id="original-file" type="file" name="file" accept={supportedFiles} required disabled={uploading} />
          <div className={styles.metadataGrid}>
            <label>Source URL <span className={styles.meta}>(optional)</span>
              <input name="source_url" type="url" placeholder="https://…" value={source} maxLength={2000} onChange={(event) => setSource(event.target.value)} />
            </label>
            <label>Licence or usage rights <span className={styles.meta}>(optional)</span>
              <input name="license_label" placeholder="e.g. My research notes" value={license} maxLength={160} onChange={(event) => setLicense(event.target.value)} />
            </label>
          </div>
          <label className={styles.checkboxLabel}>
            <input type="checkbox" name="use_semantic" value="true" />
            Send extracted text to the configured embedding provider for semantic search
          </label>
          <button disabled={uploading}>{uploading ? "Preserving and indexing…" : "Add source to project"}</button>
          <p className={styles.meta}>Uploads use local keyword indexing by default. Semantic indexing requires a configured embedding model and uses up to the first 200 passages. Digital PDFs preserve page positions; scans and images keep their original files.</p>
        </form>
        {uploadError && <p role="alert" className={styles.error}>{uploadError}</p>}
        <div className={styles.documentCards} aria-live="polite">
          {!documents.length && <p className={styles.empty}>Add your first source to begin. A source file stays private to its owner.</p>}
          {documents.map((document) => <article className={styles.documentCard} key={document.id}>
            <div><Link href={readerLink(projectId, document.id)}>{document.filename}</Link>
              <p className={styles.meta}>{document.chunk_count} passages · {(document.size_bytes / 1024).toFixed(1)} KB · {document.original_available ? "Original preserved" : "Legacy text only"}</p>
              {document.sha256 && <p className={styles.hash} title={document.sha256}>SHA-256 {document.sha256.slice(0, 20)}…</p>}
            </div>
            <button className={styles.quietButton} type="button" onClick={() => void remove(document)} aria-label={`Delete ${document.filename}`}>Delete</button>
          </article>)}
        </div>
      </section>
      <section aria-labelledby="find-source-evidence">
        <h3 id="find-source-evidence">02 / Investigate the evidence</h3>
        <p className={styles.meta}>Find exact passages, open their source context, and preserve the result as a report.</p>
        <form onSubmit={investigate} className={styles.form}>
          <label htmlFor="research-question">Question or technical terms</label>
          <input id="research-question" placeholder="What does the source report about capacity?" maxLength={300} value={query} onChange={(event) => setQuery(event.target.value)} required />
          <label className={styles.checkboxLabel}>
            <input type="checkbox" checked={semantic} onChange={(event) => setSemantic(event.target.checked)} />
            Include semantic matching
          </label>
          <p className={styles.meta}>{semantic ? "The query goes to your configured embedding service. Keyword matching remains available if embeddings cannot be used." : "Keyword matching runs locally on your project's stored passages."}</p>
          <div className={styles.actions}>
            <button disabled={!!busy || query.trim().length < 2}>{busy === "search" ? "Finding passages…" : "Find evidence"}</button>
            <button type="button" className={styles.secondaryButton} onClick={() => void buildReport()} disabled={!!busy || query.trim().length < 2}>{busy === "report" ? "Saving report…" : "Create evidence report"}</button>
          </div>
        </form>
        {researchError && <p role="alert" className={styles.error}>{researchError}</p>}
        {result && <div aria-live="polite" className={styles.searchResults}>
          <p className={styles.meta}>{result.passages.length} passages · {result.method === "local_bm25" ? "Keyword relevance" : "Keyword + semantic relevance"} · {result.indexed_passages} indexed passages</p>
          {result.fallback_reason && <p className={styles.notice}>{result.fallback_reason}</p>}
          {!result.passages.length && <p className={styles.empty}>No matching evidence. Add relevant sources or use different terms before drawing a conclusion.</p>}
          {result.passages.map((passage) => <article className={styles.card} key={`${passage.document_id}:${passage.chunk}`}>
            {passage.reader_path ? <Link href={passage.reader_path}>{passage.filename}
              {passage.page ? ` · page ${passage.page}` : ""} · passage {passage.chunk} ↗</Link>
              : <span>{passage.filename} · Passage link unavailable</span>}
            <blockquote className={styles.abstract} style={{ whiteSpace: "pre-wrap" }}>{passage.passage}</blockquote>
          </article>)}
        </div>}
      </section>
    </div>
    <section className={styles.reportSection} aria-labelledby="saved-reports">
      <div className={styles.sectionHeading}>
        <div><h3 id="saved-reports">03 / Reproducible evidence reports</h3><p className={styles.meta}>Exact source snapshots and hashes. Scientific interpretation remains subject to review.</p></div>
        <label className={styles.reportPicker}>Open a saved report
          <select value={report?.id || ""} disabled={!!busy} onChange={(event) => void openReport(event.target.value)}>
            <option value="">Select a report</option>
            {reports.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
      </div>
      {!report && <p className={styles.empty}>Create a report from your research question or reopen a previous report here.</p>}
      {report && <article className={styles.report} aria-live="polite">
        <div className={styles.sectionHeading}><h3>{report.query}</h3><span className={styles.badge}>{report.status === "evidence_found" ? "Source excerpts · review pending" : "Insufficient evidence"}</span></div>
        <p>{report.summary}</p>
        <p className={styles.meta}>Saved {new Date(report.created_at).toLocaleString()} · Extractive report v1</p>
        {report.evidence.map((item) => <div className={styles.reportEvidence} key={item.citation}>
          {item.reader_path ? <Link href={item.reader_path}>[{item.citation}] {item.filename}
            {item.page ? ` · page ${item.page}` : ""} · passage {item.chunk}</Link>
            : <span>[{item.citation}] {item.filename} · Passage link unavailable</span>}
          <blockquote className={styles.abstract} style={{ whiteSpace: "pre-wrap" }}>{item.passage}</blockquote>
          <details><summary>Source integrity</summary><p className={styles.hash}>Original: {item.source_sha256 || "Unavailable for legacy upload"}</p><p className={styles.hash}>Passage: {item.passage_sha256}</p></details>
        </div>)}
        <details><summary>Method, limitations and next steps</summary>
          <p className={styles.meta}>Retrieval: {report.retrieval.method}. {report.retrieval.fallback_reason}</p>
          <ul>{report.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
          <ol>{report.next_steps.map((item) => <li key={item}>{item}</li>)}</ol>
        </details>
        <p className={styles.hash}>Report SHA-256: {report.report_sha256}</p>
        <a className={styles.export} href={`${apiBase}${path}/research/reports/${encodeURIComponent(report.id)}/export`}>Download report with evidence snapshots ↓</a>
      </article>}
    </section>
  </section>;
}
