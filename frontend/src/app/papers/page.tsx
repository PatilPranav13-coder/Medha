"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { api, apiBase, ApiError, Project } from "@/lib/api";
import {
  catalogueLink, catalogueRequest, providerName, publicationDates, publicationKind,
  type Provider, type Publication,
} from "@/lib/source-provenance";
import styles from "./papers.module.css";
import { ResearchTools } from "./research-tools";
import { ResearchWorkbench } from "./research-workbench";

type Paper = Publication & {
  title: string;
  doi: string | null;
  authors: string[];
  year: number | null;
  venue: string;
  abstract: string;
  abstract_source_index?: number;
  sources: { provider: Provider; external_id: string; url: string }[];
};
type Result = {
  papers: Paper[];
  providers: Partial<Record<Provider, "ok" | "unavailable" | "disabled">>;
};
type Saved = { id: string; paper: Paper };
const keyFor = (paper: Paper) => paper.doi || (paper.sources.length ? `${paper.sources[0].provider}:${paper.sources[0].external_id}` : null);
const collectionPath = (id: string) => `/api/projects/${encodeURIComponent(id)}/papers`;
const messageFor = (error: unknown) => error instanceof Error ? error.message : "Something went wrong. Try again.";

function PaperDetails({ paper }: { paper: Paper }) {
  const description = [paper.authors.join(", "), paper.venue].filter(Boolean).join(" · ");
  return <>
    <div className={styles.provenance}>
      <span data-kind={paper.publication_type}>{publicationKind(paper.publication_type)}</span>
      <span>{publicationDates(paper)}</span>
    </div>
    <h3>{paper.title}</h3>
    {description && <p className={styles.meta}>{description}</p>}
    {paper.abstract && <details className={styles.abstract} open={paper.abstract.length <= 320}>
      <summary>Abstract excerpt · {providerName(paper.sources[paper.abstract_source_index ?? 0]?.provider)}</summary>
      <p>{paper.abstract}</p>
    </details>}
    <div className={styles.sources}>
      {!paper.sources.length && <span>Original link unavailable</span>}
      {paper.sources.map((source) => {
        const key = `${source.provider}:${source.external_id}`;
        const href = catalogueLink(source.url, source.provider, source.external_id);
        return href ? <a key={key} href={href} target="_blank" rel="noopener noreferrer">
          {providerName(source.provider)} ↗
        </a> : <span key={key}>{providerName(source.provider)} link unavailable</span>;
      })}
      {paper.doi && <span>DOI: {paper.doi}</span>}
    </div>
  </>;
}

export default function PaperFinder() {
  const [session, setSession] = useState<"checking" | "signed-in" | "signed-out" | "error">("checking");
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [saved, setSaved] = useState<Saved[]>([]);
  const [collectionLoading, setCollectionLoading] = useState(false);
  const [query, setQuery] = useState("");
  const [includePubMed, setIncludePubMed] = useState(false);
  const [submitted, setSubmitted] = useState(() => catalogueRequest(""));
  const [result, setResult] = useState<Result | null>(null);
  const [searching, setSearching] = useState(false);
  const [mutation, setMutation] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [collectionError, setCollectionError] = useState("");
  const [documentRevision, setDocumentRevision] = useState(0);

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
    const request = catalogueRequest(text, includePubMed);
    setSubmitted(request);
    setIncludePubMed(false);
    try {
      setResult(await api<Result>("/api/papers/search", { method: "POST", body: JSON.stringify(request) }));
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
      <Link href="/">← Nivaru workspace</Link>
      <Link href="/lab">Computational Lab →</Link>
    </header>
    <section className={styles.intro}>
      <p>NIVARU RESEARCH / 01</p>
      <h1>Research Lab</h1>
      <p>Discover literature, read original sources, compare evidence and preserve a reproducible report.</p>
    </section>
    {session === "checking" && <p role="status">Checking your session…</p>}
    {session === "signed-out" && <p><Link href="/">Sign in to Nivaru</Link> to search and organise papers.</p>}
    {session === "error" && <p role="alert">Could not open the workspace. Check that the API is running and reload.</p>}
    {session === "signed-in" && <>
    <div className={styles.columns}>
      <section className={styles.panel} aria-labelledby="discovery-title">
        <h2 id="discovery-title">Discover papers</h2>
        <form onSubmit={search} className={styles.form}>
          <label htmlFor="paper-query">Research topic, title, or DOI</label>
          <div>
            <input id="paper-query" aria-describedby="paper-disclosure" value={query} maxLength={300} required onChange={(event) => setQuery(event.target.value)}
              placeholder="e.g. Solid-state battery electrolytes" />
            <button disabled={searching || query.trim().length < 2}>{searching ? "Searching…" : "Search"}</button>
          </div>
          <label className={styles.checkboxLabel}>
            <input type="checkbox" aria-describedby="paper-disclosure" checked={includePubMed} disabled={searching}
              onChange={(event) => setIncludePubMed(event.target.checked)} />
            Include PubMed
          </label>
          <small id="paper-disclosure">
            Your query goes to enabled catalogues. This checkbox adds PubMed for one search. Keep confidential details out.
          </small>
          {includePubMed && <small>In Research chat, turn on Web sources and ask “Find PubMed papers on …” to search PubMed alone.</small>}
        </form>
        {searchError && <p role="alert">{searchError}</p>}
        {result && <div aria-live="polite">
          <p className={styles.meta}>{result.papers.length} results for “{submitted.query}” · Catalogue metadata and available abstracts only.</p>
          {submitted.pubmed && (!result.providers.pubmed || result.providers.pubmed === "disabled") &&
            <p className={styles.notice}>PubMed is disabled on this server. Only the other enabled catalogues received this query.</p>}
          <ul className={styles.status}>{Object.entries(result.providers).map(([provider, status]) => (
            provider === "pubmed" && !submitted.pubmed ? null :
              <li key={provider}>{providerName(provider as Provider)} · {status === "ok" ? "searched" : status}</li>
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
        {projectId && <ResearchTools key={`tools-${projectId}-${documentRevision}`} projectId={projectId} activeSearch={result ? submitted.query : ""} onLoadSearch={(text) => { setIncludePubMed(false); setQuery(text); }} />}
      </section>
    </div>
    {projectId && <ResearchWorkbench key={projectId} projectId={projectId} onDocumentsChanged={() => setDocumentRevision((revision) => revision + 1)} />}
    </>}
  </main>;
}
