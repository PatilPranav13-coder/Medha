"use client";

import { FormEvent, useEffect, useState } from "react";
import Link from "next/link";
import { api, apiBase, DocumentFile } from "@/lib/api";
import { linkPassages, type PassageSnapshot } from "@/lib/passage-reader.mjs";
import styles from "./papers.module.css";

type Search = { id: string; query: string };
type Passage = PassageSnapshot & { reader_path?: string | null };
type Comparison = {
  query: string;
  method: string;
  documents: { document_id: string; filename: string; passages: Passage[] }[];
};

function readable(error: unknown) {
  return error instanceof Error ? error.message : "Could not complete this action.";
}

const projectPath = (id: string) => `/api/projects/${encodeURIComponent(id)}`;
const cite = (id: string, p: Passage) =>
  `${apiBase}${projectPath(id)}/research/citations/${encodeURIComponent(p.document_id)}/${p.chunk}`;
const position = (p: Passage) => p.page ? `PDF page ${p.page}, passage ${p.chunk}` : `Passage ${p.chunk} (page unavailable)`;

export function ResearchTools({ projectId, activeSearch, onLoadSearch }: {
  projectId: string; activeSearch: string; onLoadSearch: (query: string) => void;
}) {
  const [searches, setSearches] = useState<Search[]>([]);
  const [docs, setDocs] = useState<DocumentFile[]>([]);
  const [chosen, setChosen] = useState<string[]>([]);
  const [term, setTerm] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [searchError, setSearchError] = useState("");
  const [compareError, setCompareError] = useState("");
  const [saving, setSaving] = useState(false);
  const [comparing, setComparing] = useState(false);
  const path = projectPath(projectId);
  const research = path + "/research";

  useEffect(() => {
    const controller = new AbortController();
    api<Search[]>(research + "/searches", { signal: controller.signal }).then(setSearches).catch((error) => {
      if (!controller.signal.aborted) setSearchError(readable(error));
    });
    api<DocumentFile[]>(path + "/documents", { signal: controller.signal }).then(setDocs).catch((error) => {
      if (!controller.signal.aborted) setCompareError(readable(error));
    });
    return () => controller.abort();
  }, [path, research]);

  async function updateSearch(id?: string) {
    if (saving) return;
    setSaving(true);
    setSearchError("");
    try {
      if (id) {
        await api<void>(`${research}/searches/${encodeURIComponent(id)}`, { method: "DELETE" });
        setSearches((prior) => prior.filter((item) => item.id !== id));
      } else {
        const row = await api<Search>(research + "/searches", {
          method: "POST", body: JSON.stringify({ query: activeSearch }),
        });
        setSearches((prior) => [row, ...prior.filter((item) => item.id !== row.id)]);
      }
    } catch (error) {
      setSearchError(readable(error));
    } finally {
      setSaving(false);
    }
  }

  async function run(event: FormEvent) {
    event.preventDefault();
    if (comparing || chosen.length < 2 || term.trim().length < 2) return;
    setComparing(true);
    setCompareError("");
    setComparison(null);
    try {
      const result = await api<Comparison>(research + "/compare", {
        method: "POST", body: JSON.stringify({ query: term.trim(), document_ids: chosen }),
      });
      const documents = await Promise.all(result.documents.map(async doc => ({
        ...doc, passages: await linkPassages(projectId, doc.passages, doc.document_id),
      })));
      setComparison({ ...result, documents });
    } catch (error) {
      setCompareError(readable(error));
    } finally {
      setComparing(false);
    }
  }

  function download(result: Comparison) {
    const oneLine = (value: string) => value.replace(/[\r\n]+/g, " ");
    const parts = ["Nivaru | Evidence comparison", "", "Search terms: " + oneLine(result.query), result.method];
    for (const doc of result.documents) {
      parts.push("", oneLine(doc.filename));
      if (!doc.passages.length) parts.push("No matching passage was found. This does not establish that evidence is absent from the source.");
      for (const p of doc.passages) parts.push(position(p), "Private citation: " + cite(projectId, p), p.passage, "");
    }
    const url = URL.createObjectURL(new Blob([parts.join("\n") + "\n"], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "nivaru-evidence-comparison.txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <>
    <section className={styles.evidence} aria-labelledby="saved-searches">
      <h2 id="saved-searches">Saved scholarly searches</h2>
      <p className={styles.meta}>Saved searches stay in this project. Choosing one loads the text without contacting a provider.</p>
      <button type="button" onClick={() => void updateSearch()} disabled={
        saving || activeSearch.length < 2 || searches.some((item) => item.query === activeSearch)
      }>Save latest search</button>
      {searchError && <p role="alert">{searchError}</p>}
      <ul>{searches.map((item) => <li className={styles.savedQuery} key={item.id}>
        <button type="button" onClick={() => onLoadSearch(item.query)}>{item.query}</button>
        <button type="button" onClick={() => void updateSearch(item.id)} disabled={saving}
          aria-label={`Remove saved search ${item.query}`}>Remove</button>
      </li>)}</ul>
    </section>
    <section className={styles.evidence} aria-labelledby="comparison">
      <h2 id="comparison">Compare evidence across files</h2>
      <p className={styles.meta}>Choose two to five uploaded documents. Nivaru finds matching excerpts in each file without sending your data to a model.</p>
      {docs.length < 2 ? <p>Add at least two files to the source library below to compare their evidence.</p> : <form className={styles.form} onSubmit={run}>
        <fieldset className={styles.documentList}>
          <legend>Documents to compare</legend>
          {docs.map((doc) => (
            <label key={doc.id}>
              <input type="checkbox" checked={chosen.includes(doc.id)} disabled={
                comparing || (chosen.length >= 5 && !chosen.includes(doc.id))
              } onChange={(event) => {
                const checked = event.target.checked;
                setChosen((ids) => checked ? [...ids, doc.id] : ids.filter((id) => id !== doc.id));
                setComparison(null);
              }} />
              {doc.filename}
            </label>
          ))}
        </fieldset>
        <label htmlFor="comparison-term">Shared terms to compare</label>
        <div><input id="comparison-term" maxLength={300} value={term} onChange={(event) => setTerm(event.target.value)} />
          <button disabled={comparing || chosen.length < 2 || term.trim().length < 2}>
            {comparing ? "Comparing…" : "Compare files"}
          </button></div>
      </form>}
      {compareError && <p role="alert">{compareError}</p>}
      {comparison && <div aria-live="polite">
        <p className={styles.meta}>{comparison.method}</p>
        {comparison.documents.map((doc) => <article key={doc.document_id} className={styles.card}>
          <h3>{doc.filename}</h3>
          {!doc.passages.length && <p>No matching passage in this file.</p>}
          {doc.passages.map((p) => <div key={p.chunk}>
            {p.reader_path ? <Link href={p.reader_path}>{position(p)} ↗</Link>
              : <span>{position(p)} · Passage link unavailable</span>}
            <blockquote className={styles.abstract} style={{ whiteSpace: "pre-wrap" }}>{p.passage}</blockquote>
          </div>)}
        </article>)}
        <button type="button" className={styles.export} onClick={() => download(comparison)}>Download evidence comparison</button>
      </div>}
    </section>
  </>;
}
