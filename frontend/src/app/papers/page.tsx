"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { api, apiBase, ApiError, Project } from "@/lib/api";
import styles from "./papers.module.css";
import { ResearchTools } from "./research-tools";

type Provider = "crossref" | "openalex" | "semantic_scholar";
type Paper = {
  title: string;
  doi: string | null;
  authors: string[];
  year: number | null;
  venue: string;
  abstract: string;
  sources: { provider: Provider; external_id: string; url: string }[];
};
type Result = {
  papers: Paper[];
  providers: Record<Provider, "ok" | "unavailable" | "disabled">;
};
type Saved = { id: string; paper: Paper };
const providerName: Record<Provider, string> = {
  crossref: "Crossref",
  openalex: "OpenAlex",
  semantic_scholar: "Semantic Scholar",
};

const keyFor = (paper: Paper) => paper.doi || `${paper.sources[0].provider}:${paper.sources[0].external_id}`;
const collectionPath = (id: string) => `/api/projects/${encodeURIComponent(id)}/papers`;
const messageFor = (error: unknown) => error instanceof Error ? error.message : "Something went wrong. Try again.";

function PaperDetails({ paper }: { paper: Paper }) {
  return <>
    <h3>{paper.title}</h3>
    <p className={styles.meta}>{[paper.authors.join(", "), paper.year, paper.venue].filter(Boolean).join(" · ")}</p>
    {paper.abstract && <p className={styles.abstract}>{paper.abstract}</p>}
    <div className={styles.sources}>
      {paper.sources.map((source) => (
        <a key={`${source.provider}:${source.external_id}`} href={source.url} target="_blank" rel="noopener noreferrer">
          {providerName[source.provider]} ↗
        </a>
      ))}
      {paper.doi && <span>DOI: {paper.doi}</span>}
    </div>
  </>;
}

type Passage = { document_id: string; filename: string; page: number | null; chunk: number; passage: string };

function EvidenceSearch({ projectId }: { projectId: string }) {
  const [query, setQuery] = useState("");
  const [matches, setMatches] = useState<Passage[] | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || query.trim().length < 2) return;
    setBusy(true); setError(""); setMatches(null);
    try {
      setMatches(await api<Passage[]>(`/api/projects/${encodeURIComponent(projectId)}/evidence`, {
        method: "POST", body: JSON.stringify({ query: query.trim() }),
      }));
    } catch (failure) {
      setError(messageFor(failure));
    } finally {
      setBusy(false);
    }
  }

  return <section className={styles.evidence} aria-labelledby="evidence-title">
    <h2 id="evidence-title">Find evidence in project files</h2>
    <p className={styles.meta}>Search files you uploaded in the workspace. This returns stored excerpts, not generated answers.</p>
    <form className={styles.form} onSubmit={search}>
      <label htmlFor="evidence-query">Technical terms to find</label>
      <div><input id="evidence-query" maxLength={300} value={query} onChange={(event) => setQuery(event.target.value)} />
        <button disabled={busy || query.trim().length < 2}>{busy ? "Finding…" : "Find passages"}</button></div>
    </form>
    {error && <p role="alert">{error}</p>}
    {matches && <div aria-live="polite">
      {matches.length === 0 && <p>No matching passages were found in this project.</p>}
      {matches.map((match) => <article className={styles.card} key={`${match.document_id}:${match.chunk}`}>
        <h3>{match.filename}</h3>
        <p className={styles.meta}>{match.page ? `PDF page ${match.page}` : `Page unknown · passage ${match.chunk}`}</p>
        <blockquote className={styles.abstract}>{match.passage}</blockquote>
      </article>)}
    </div>}
  </section>;
}

export default function PaperFinder() {
  const [session, setSession] = useState<"checking" | "signed-in" | "signed-out" | "error">("checking");
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [saved, setSaved] = useState<Saved[]>([]);
  const [collectionLoading, setCollectionLoading] = useState(false);
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [searching, setSearching] = useState(false);
  const [mutation, setMutation] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [collectionError, setCollectionError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    api<Project[]>("/api/projects", { signal: controller.signal }).then((data) => {
      setProjects(data);
      setCollectionLoading(data.length > 0);
      setProjectId(data[0]?.id || "");
      setSession("signed-in");
    }).catch((error) => {
      if (controller.signal.aborted) return;
      setSession(error instanceof ApiError && error.status === 401 ? "signed-out" : "error");
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!projectId) return;
    const controller = new AbortController();
    api<Saved[]>(collectionPath(projectId), { signal: controller.signal }).then((data) => {
      if (!controller.signal.aborted) setSaved(data);
    }).catch((error) => {
      if (!controller.signal.aborted) setCollectionError(messageFor(error));
    }).finally(() => {
      if (!controller.signal.aborted) setCollectionLoading(false);
    });
    return () => controller.abort();
  }, [projectId]);

  async function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = query.trim();
    if (text.length < 2 || searching) return;
    setSearching(true);
    setSearchError("");
    setResult(null);
    setSubmitted(text);
    try {
      setResult(await api<Result>("/api/papers/search", { method: "POST", body: JSON.stringify({ query: text }) }));
    } catch (error) {
      setSearchError(messageFor(error));
    } finally {
      setSearching(false);
    }
  }

  async function save(paper: Paper) {
    if (!projectId || collectionLoading || mutation) return;
    setMutation(true);
    setCollectionError("");
    try {
      const row = await api<Saved>(collectionPath(projectId), { method: "POST", body: JSON.stringify(paper) });
      setSaved((items) => items.some((item) => item.id === row.id) ? items : [row, ...items]);
    } catch (error) {
      setCollectionError(messageFor(error));
    } finally {
      setMutation(false);
    }
  }

  async function remove(id: string) {
    if (!projectId || collectionLoading || mutation) return;
    setMutation(true);
    setCollectionError("");
    try {
      await api<void>(`${collectionPath(projectId)}/${encodeURIComponent(id)}`, { method: "DELETE" });
      setSaved((items) => items.filter((row) => row.id !== id));
    } catch (error) {
      setCollectionError(messageFor(error));
    } finally {
      setMutation(false);
    }
  }

  return <main className={styles.shell}>
    <header className={styles.header}>
      <Link href="/">← Medha workspace</Link>
      <span>RESEARCH LAB</span>
    </header>
    <section className={styles.intro}>
      <p>MEDHA RESEARCH / 01</p>
      <h1>Paper Finder</h1>
      <p>Discover scholarly papers, trace each record to its source, and collect references for your project.</p>
    </section>
    {session === "checking" && <p role="status">Checking your session…</p>}
    {session === "signed-out" && <p><Link href="/">Sign in to Medha</Link> to search and organise papers.</p>}
    {session === "error" && <p role="alert">Could not open the workspace. Check that the API is running and reload.</p>}
    {session === "signed-in" && <div className={styles.columns}>
      <section className={styles.panel} aria-labelledby="discovery-title">
        <h2 id="discovery-title">Discover papers</h2>
        <form onSubmit={search} className={styles.form}>
          <label htmlFor="paper-query">Research topic, title, or DOI</label>
          <div>
            <input id="paper-query" value={query} maxLength={300} required onChange={(event) => setQuery(event.target.value)}
              placeholder="e.g. Solid-state battery electrolytes" />
            <button disabled={searching || query.trim().length < 2}>{searching ? "Searching…" : "Search"}</button>
          </div>
          <small>Only the text you submit is sent to enabled scholarly providers. Don’t include confidential material.</small>
        </form>
        {searchError && <p role="alert">{searchError}</p>}
        {result && <div aria-live="polite">
          <p className={styles.meta}>{result.papers.length} results for “{submitted}” · Metadata only; paper text not verified.</p>
          <ul className={styles.status}>{Object.entries(result.providers).map(([provider, status]) => (
            <li key={provider}>{providerName[provider as Provider]}: {status === "ok" ? "searched" : status}</li>
          ))}</ul>
          {!result.papers.length && <p>No paper metadata returned. You can try a different topic or check provider availability.</p>}
          {result.papers.map((paper) => {
            const isSaved = saved.some((row) => keyFor(row.paper) === keyFor(paper));
            return <article className={styles.card} key={keyFor(paper)}>
              <PaperDetails paper={paper} />
              <button type="button" onClick={() => save(paper)} disabled={!projectId || mutation || isSaved || collectionLoading}>
                {isSaved ? "Saved" : "Save to project"}
              </button>
            </article>;
          })}
        </div>}
      </section>
      <section className={styles.panel} aria-labelledby="collection-title">
        <h2 id="collection-title">Project collection</h2>
        {projects.length ? <>
          <label htmlFor="paper-project">Project</label>
          <select id="paper-project" value={projectId} disabled={mutation} onChange={(event) => {
            setSaved([]); setCollectionError(""); setCollectionLoading(true); setProjectId(event.target.value);
          }}>
            {projects.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
          </select>
          {saved.length > 0 && <a className={styles.export} href={`${apiBase}${collectionPath(projectId)}/export`}>Download RIS bibliography</a>}
          {collectionLoading && <p role="status">Loading references…</p>}
          {!saved.length && !collectionLoading && <p>Save a search result to start this collection.</p>}
        </> : <p><Link href="/">Create a project in the workspace</Link> to save papers.</p>}
        {collectionError && <p role="alert">{collectionError}</p>}
        {saved.map(({ id, paper }) => <article className={styles.card} key={id}>
          <PaperDetails paper={paper} />
          <button type="button" disabled={mutation || collectionLoading} onClick={() => remove(id)}>Remove</button>
        </article>)}
        {projectId && <EvidenceSearch key={`evidence-${projectId}`} projectId={projectId} />}
        {projectId && <ResearchTools key={`tools-${projectId}`} projectId={projectId} activeSearch={result ? submitted : ""} onLoadSearch={setQuery} />}
      </section>
    </div>}
  </main>;
}
