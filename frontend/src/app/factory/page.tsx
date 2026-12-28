"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, Folder, Plus } from "lucide-react";
import { Suspense, type FormEvent, useCallback, useEffect, useState } from "react";
import { api, ApiError, type Project } from "@/lib/api";
import { BriefForm } from "./brief";
import { RunView } from "./run";
import { human, isRunId, projectPath, type Brief, type Catalog, type FactoryRun, type RunSummary } from "./types";
import styles from "./factory.module.css";

function href(project: string, run?: string) {
  const params = new URLSearchParams({ project });
  if (run) params.set("run", run);
  return "/factory?" + params.toString();
}

function ProjectRuns({ project, selected }: { project: string; selected: string | null }) {
  const router = useRouter();
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [more, setMore] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    const abort = new AbortController();
    Promise.all([api<RunSummary[]>(projectPath(project), { signal: abort.signal }),
      api<Catalog>(projectPath(project) + "/catalog", { signal: abort.signal })]).then(([data, capabilities]) => {
      if (!abort.signal.aborted) { setRuns(data); setMore(data.length === 50); setCatalog(capabilities); setError(""); }
    }).catch(failure => {
      if (!abort.signal.aborted) setError(failure instanceof Error ? failure.message : "Could not load runs.");
    });
    return () => abort.abort();
  }, [project, refresh]);

  const onUpdate = useCallback((run: FactoryRun) => {
    setRuns(items => {
      const prior = items.find(item => item.id === run.id);
      if (prior && prior.status === run.status && prior.description === run.description) return items;
      const summary = { id: run.id, description: run.description, status: run.status };
      return prior ? items.map(item => item.id === run.id ? summary : item) : [summary, ...items];
    });
  }, []);

  async function create(brief: Brief) {
    if (creating) return;
    setCreating(true); setError("");
    try {
      const run = await api<FactoryRun>(projectPath(project), { method: "POST", body: JSON.stringify(brief) });
      onUpdate(run); router.push(href(project, run.id), { scroll: false });
    } catch (issue) { setError(issue instanceof Error ? issue.message : "The main agent could not accept the brief."); }
    finally { setCreating(false); }
  }
  async function older() {
    setLoadingMore(true);
    try {
      const data = await api<RunSummary[]>(projectPath(project) + "?offset=" + runs.length);
      setRuns(current => [...new Map([...current, ...data].map(run => [run.id, run])).values()]);
      setMore(data.length === 50);
    } catch (issue) { setError(issue instanceof Error ? issue.message : "Could not load older runs."); }
    finally { setLoadingMore(false); }
  }

  const active = selected ?? runs[0]?.id ?? "new";
  return <section className={styles.container}>
    <div className={styles.switcher}>
      <label className={styles.field}>Development run<select value={active} disabled={creating || !catalog}
        onChange={e => router.push(href(project, e.target.value), { scroll: false })}>
        <option value="new">New app brief</option>
        {active !== "new" && !runs.some(item => item.id === active) && <option value={active}>Selected run</option>}
        {runs.map(run => <option key={run.id} value={run.id}>{run.description.slice(0, 100)} · {human(run.status)}</option>)}
      </select></label>
      {more && <button className="secondary-button" disabled={loadingMore} onClick={() => void older()}>Load older runs</button>}
      {active !== "new" && <Link className="secondary-button" href={href(project, "new")}><Plus size={15} />New app brief</Link>}
    </div>
    {error && <p className={styles.error} role="alert">{error}
      {!catalog && <button className="secondary-button" onClick={() => setRefresh(n => n + 1)}>Retry</button>}</p>}
    {!catalog ? !error && <p role="status">Loading development runs…</p> : active === "new" ?
      <BriefForm busy={creating} submit={brief => void create(brief)} catalog={catalog} /> :
      !isRunId(active) ? <p className={styles.error} role="alert">Invalid run link. Choose a development run above.</p> :
      <RunView key={active} project={project} id={active} initialWorkers={catalog.workers} onUpdate={onUpdate} />}
  </section>;
}

function DeveloperPage() {
  const params = useSearchParams();
  const router = useRouter();
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [signedOut, setSignedOut] = useState(false);
  const [error, setError] = useState("");
  const [create, setCreate] = useState(false);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    const theme = window.localStorage.getItem("medha-theme");
    if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
    api<Project[]>("/api/projects", { signal: abort.signal }).then(data => {
      if (!abort.signal.aborted) setProjects(data);
    }).catch(issue => { if (!abort.signal.aborted) {
      if (issue instanceof ApiError && issue.status === 401) setSignedOut(true);
      else setError(issue instanceof Error ? issue.message : "Could not load projects.");
    }}).finally(() => { if (!abort.signal.aborted) setLoading(false); });
    return () => abort.abort();
  }, []);

  async function createProject(event: FormEvent) {
    event.preventDefault();
    if (busy || !name.trim()) return;
    setBusy(true); setError("");
    try {
      const item = await api<Project>("/api/projects", { method: "POST", body: JSON.stringify({ name: name.trim() }) });
      setProjects(current => [item, ...current]); setName(""); setCreate(false);
      router.push(href(item.id, "new"), { scroll: false });
    } catch (issue) { setError(issue instanceof Error ? issue.message : "Could not create project."); }
    finally { setBusy(false); }
  }
  const requested = params.get("project");
  const project = requested ? projects.find(item => item.id === requested) : projects[0];
  return <main className={styles.page}>
    <header><Link className={styles.back} href="/"><ArrowLeft size={15} /> Workspace</Link>
      <div className={styles.masthead}><h1>Nivaru App Developer</h1>
        {!signedOut && !loading && <div className={styles.projectControls}>
          {projects.length > 0 && <label className={styles.inlineField}><Folder size={16} /><span className="visually-hidden">Project</span>
            <select aria-label="Project" value={project?.id || ""} onChange={e => router.push(href(e.target.value), { scroll: false })}>
              {!project && <option value="" disabled>Select a project</option>}
              {projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>}
          <button className="secondary-button" onClick={() => setCreate(value => !value)}><Plus size={15}/>New project</button>
        </div>}
      </div>
    </header>
    {loading && <p role="status">Loading projects…</p>}
    {signedOut && <p className={styles.panel}><Link href="/">Sign in to Nivaru</Link> to open your App Developer workspace.</p>}
    {error && <p className={styles.error} role="alert">{error}</p>}
    {create && !signedOut && <form className={`${styles.panel} ${styles.createProject}`} onSubmit={createProject}>
      <label className={styles.field}>Project name<input required maxLength={120} value={name} onChange={e => setName(e.target.value)} autoFocus /></label>
      <button className="primary-button" disabled={busy || !name.trim()}>Create project</button>
      <button type="button" className="secondary-button" disabled={busy} onClick={() => setCreate(false)}>Cancel</button>
    </form>}
    {!signedOut && !loading && !project && !error && !create && <p className={styles.empty}>{requested ? "This project is unavailable. Choose one of your projects to continue." : "Create a project to start your first app brief."}</p>}
    {project && <ProjectRuns key={project.id} project={project.id} selected={params.get("run")} />}
  </main>;
}

export default function AppDeveloper() {
  return <Suspense fallback={<main className={styles.page}><p role="status">Loading App Developer…</p></main>}><DeveloperPage /></Suspense>;
}
