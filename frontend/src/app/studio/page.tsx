"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { Code2, Download, FileCode2, FolderOpen, Plus, Save, Eye, RotateCcw, Trash2, ArrowLeft } from "lucide-react";
import { api, apiBase, ApiError, Project } from "@/lib/api";
import { studioExecutionLabel } from "@/lib/reproduction";
import styles from "./studio.module.css";

type SourceFile = { path: string; content: string; sha256: string };
type Revision = { revision: number; created_at: string; change: string; sha256: string };
type StudioApp = { id: string; project_id: string; name: string; brief: string; template: string; revision: number; current_revision: number; file_count: number; sha256: string; history: Revision[]; files: SourceFile[]; execution_status?: string; test_evidence?: unknown };
type Preview = { html: string; notice: string; revision: number };
type Summary = Omit<StudioApp, "files">;
const messageFor = (error: unknown) => error instanceof Error ? error.message : "Studio could not complete this request.";
const appPath = (id: string) => `/api/studio/apps/${encodeURIComponent(id)}`;
const projectPath = (id: string) => `/api/studio/projects/${encodeURIComponent(id)}/apps`;

async function readApp(id: string, revision?: number): Promise<[StudioApp, Preview]> {
  const query = revision ? `?revision=${revision}` : "";
  return Promise.all([api<StudioApp>(`${appPath(id)}${query}`), api<Preview>(`${appPath(id)}/preview${query}`)]);
}

export default function StudioPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [apps, setApps] = useState<Summary[]>([]);
  const [selected, setSelected] = useState<StudioApp | null>(null);
  const [path, setPath] = useState("");
  const [editor, setEditor] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState(true);
  const [signedOut, setSignedOut] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [showCreate, setShowCreate] = useState(false);
  const [name, setName] = useState("Experiment notebook");
  const [brief, setBrief] = useState("Track hypotheses, methods, observations, and outcomes for my research project.");
  const [newProject, setNewProject] = useState("");
  const [newPath, setNewPath] = useState("");
  const [panel, setPanel] = useState<"editor" | "preview">("editor");
  const currentFile = selected?.files.find(file => file.path === path);
  const dirty = !!currentFile && editor !== currentFile.content;
  const historical = !!selected && selected.revision !== selected.current_revision;
  const isReproduction = selected?.template === "agent-reproduction-v1";

  useEffect(() => {
    let live = true;
    async function start() {
      try {
        const items = await api<Project[]>("/api/projects");
        if (!live) return;
        setProjects(items);
        const requested = new URLSearchParams(window.location.search).get("app");
        const requestedApp = requested ? await readApp(requested) : null;
        if (!live) return;
        const project = requestedApp ? items.find((item) => item.id === requestedApp[0].project_id) : items[0];
        if (requestedApp && !project) throw new Error("The linked application is not available in your projects.");
        if (project) {
          setProjectId(project.id);
          const list = await api<Summary[]>(projectPath(project.id));
          if (!live) return;
          setApps(list);
          if (requestedApp || list[0]) {
            const [record, rendered] = requestedApp ?? await readApp(list[0].id);
            if (!live) return;
            setSelected(record); setPreview(rendered);
            const first = record.files.find(file => file.path === "README.md") || record.files[0];
            setPath(first.path); setEditor(first.content);
          }
        }
      } catch (failure) {
        if (live) { setSignedOut(failure instanceof ApiError && failure.status === 401); setError(messageFor(failure)); }
      } finally { if (live) setBusy(false); }
    }
    void start();
    return () => { live = false; };
  }, []);

  function accept(record: StudioApp, rendered: Preview, preferred = path) {
    setSelected(record); setPreview(rendered);
    const file = record.files.find(item => item.path === preferred) || record.files.find(item => item.path === "README.md") || record.files[0];
    setPath(file.path); setEditor(file.content);
  }

  function canLeave() { return !dirty || window.confirm("Discard the unsaved changes in this file?"); }

  async function openApp(id: string, revision?: number) {
    if (!canLeave()) return;
    setBusy(true); setError(""); setNotice("");
    try { const [record, rendered] = await readApp(id, revision); accept(record, rendered); setShowCreate(false); }
    catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function changeProject(id: string) {
    if (!canLeave()) return;
    setBusy(true); setError(""); setNotice(""); setProjectId(id); setSelected(null); setPreview(null); setApps([]);
    try {
      const list = await api<Summary[]>(projectPath(id)); setApps(list);
      if (list[0]) { const [record, rendered] = await readApp(list[0].id); accept(record, rendered, "README.md"); }
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function createProject(event: FormEvent) {
    event.preventDefault(); if (!newProject.trim() || busy) return;
    setBusy(true); setError("");
    try {
      const project = await api<Project>("/api/projects", { method: "POST", body: JSON.stringify({ name: newProject.trim() }) });
      setProjects([...projects, project]); setProjectId(project.id); setNewProject(""); setShowCreate(true);
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function createApp(event: FormEvent) {
    event.preventDefault(); if (!projectId || busy || !canLeave()) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const record = await api<StudioApp>(projectPath(projectId), { method: "POST", body: JSON.stringify({ name, brief }) });
      const rendered = await api<Preview>(`${appPath(record.id)}/preview`);
      accept(record, rendered, "README.md"); setApps([record, ...apps]); setShowCreate(false);
      setNotice("Template created. Review its source, edit files, and download the complete application.");
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function save(targetPath = path, content = editor) {
    if (!selected || historical || busy) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const record = await api<StudioApp>(`${appPath(selected.id)}/files`, { method: "PATCH", body: JSON.stringify({ path: targetPath, content, expected_revision: selected.current_revision }) });
      const rendered = await api<Preview>(`${appPath(record.id)}/preview`);
      accept(record, rendered, targetPath); setApps(apps.map(item => item.id === record.id ? record : item)); setNewPath("");
      setNotice(`Saved revision ${record.revision}. The source has not been executed.`);
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function restore() {
    if (!selected || !historical || busy) return;
    setBusy(true); setError("");
    try {
      const record = await api<StudioApp>(`${appPath(selected.id)}/restore`, { method: "POST", body: JSON.stringify({ revision: selected.revision, expected_revision: selected.current_revision }) });
      const rendered = await api<Preview>(`${appPath(record.id)}/preview`);
      accept(record, rendered); setApps(apps.map(item => item.id === record.id ? record : item)); setNotice(`Restored as revision ${record.revision}. Earlier revisions remain available.`);
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function removeFile() {
    if (!selected || busy || historical || !window.confirm(`Delete ${path} from the next revision? Earlier revisions will retain it.`)) return;
    setBusy(true); setError("");
    try {
      const record = await api<StudioApp>(`${appPath(selected.id)}/delete-file`, { method: "POST", body: JSON.stringify({ path, expected_revision: selected.current_revision }) });
      const rendered = await api<Preview>(`${appPath(record.id)}/preview`);
      accept(record, rendered, "README.md"); setApps(apps.map(item => item.id === record.id ? record : item)); setNotice("File removed from the latest revision.");
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  async function removeApp() {
    if (!selected || busy || !window.confirm(`Delete ${selected.name} and all its saved revisions? Download a ZIP first if you need a copy.`)) return;
    setBusy(true); setError("");
    try {
      await api<void>(appPath(selected.id), { method: "DELETE" });
      const remaining = apps.filter(item => item.id !== selected.id);
      setApps(remaining); setSelected(null); setPreview(null);
      if (remaining[0]) { const [record, rendered] = await readApp(remaining[0].id); accept(record, rendered, "README.md"); }
      setNotice("Application and saved revisions deleted.");
    } catch (failure) { setError(messageFor(failure)); }
    finally { setBusy(false); }
  }

  return <main className={styles.page}>
    <header className={styles.header}>
      <Link href="/" className={styles.back}><ArrowLeft size={16} /> Workspace</Link>
      <div className={styles.brand}><Code2 size={22} /><span>Medha <strong>Studio</strong></span><small>BUILD / INSPECT / ITERATE</small></div>
      <Link href="/reproduce">Reproduce a result ↗</Link>
    </header>
    {isReproduction ? <section className={styles.intro}><div><p className={styles.eyebrow}>FROM PAPER TO ANALYSIS</p><h1>Inspect the analysis<br /><span>behind your result.</span></h1><p>Review the saved computation, source evidence, and versioned files. Source edits create a new revision with its own execution status.</p></div><div className={styles.scope}><span className={styles.badge}>Imported analysis</span><h2>Paper + dataset</h2><p>Python · CSV · HTML & SVG</p><ul><li>Source snapshots and a declared numeric target</li><li>Analysis code, test evidence, and a plot</li><li>Downloadable files for independent review</li></ul><small>Test evidence applies only to the exact imported revision. Browser interaction remains unverified.</small></div></section> : <section className={styles.intro}><div><p className={styles.eyebrow}>A WORKING STARTING POINT</p><h1>Turn an idea into<br /><span>software you can inspect.</span></h1><p>Start with a complete experiment tracker. Read every file, shape it to your project, and keep a record of every revision.</p></div><div className={styles.scope}><span className={styles.badge}>Reviewed template</span><h2>Experiment tracker</h2><p>FastAPI · SQLite · HTML & JavaScript</p><ul><li>Hypotheses, observations, and status</li><li>Persistent records and JSON export</li><li>API tests, setup guide, and Dockerfile</li></ul><small>Your brief is saved as requirements. Custom features beyond this template still need implementation.</small></div></section>}
    {error && <div className={styles.error} role="alert">{error} {signedOut && <Link href="/">Sign in to open Studio.</Link>}</div>}
    {notice && <div className={styles.notice} role="status">{notice}</div>}
    {!signedOut && <>
      <section className={styles.controls}>
        <label><FolderOpen size={16} /> Research project<select aria-label="Research project" value={projectId} disabled={busy || !projects.length} onChange={event => void changeProject(event.target.value)}>{!projects.length && <option value="">Create a project below</option>}{projects.map(project => <option value={project.id} key={project.id}>{project.name}</option>)}</select></label>
        {!!apps.length && <label>Application<select aria-label="Studio application" value={selected?.id || ""} disabled={busy} onChange={event => void openApp(event.target.value)}>{apps.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>}
        <button className={styles.primary} disabled={busy || !projectId} onClick={() => setShowCreate(!showCreate)}><Plus size={16} /> New application</button>
      </section>
      {!projects.length && !busy && <form className={styles.create} onSubmit={createProject}><h2>Create a research project first</h2><p>Source files and their history stay private to your project.</p><label>Project name<input required maxLength={120} value={newProject} onChange={event => setNewProject(event.target.value)} placeholder="My laboratory tools" /></label><button className={styles.primary} disabled={!newProject.trim()}>Create project</button></form>}
      {(showCreate || (!selected && !!projectId && !busy)) && <form className={styles.create} onSubmit={createApp}><div><p className={styles.eyebrow}>EXPERIMENT TRACKER TEMPLATE</p><h2>Give your application a purpose.</h2></div><label>Application name<input required maxLength={100} value={name} onChange={event => setName(event.target.value)} /></label><label>Requirements / brief<textarea required minLength={10} maxLength={4000} rows={3} value={brief} onChange={event => setBrief(event.target.value)} /></label><p>The template includes the features shown above. Creation writes source files; it does not install packages, start a server, or implement additional features from the brief.</p><button className={styles.primary} disabled={busy || !name.trim() || brief.trim().length < 10}><Code2 size={16} /> Create complete source project</button></form>}
      {busy && !selected && <p className={styles.loading} role="status">Opening your Studio workspace…</p>}
      {selected && <section className={styles.workbench} aria-label="Application source editor">
        <div className={styles.appbar}><div><h2>{selected.name}</h2><span>{selected.file_count} files · {historical ? "Historical revision" : "Saved source"} · {studioExecutionLabel(selected)}</span></div><div className={styles.actions}><label>Revision<select aria-label="Revision" value={selected.revision} disabled={busy} onChange={event => void openApp(selected.id, Number(event.target.value))}>{[...selected.history].reverse().map(item => <option key={item.revision} value={item.revision}>v{item.revision} · {item.change}</option>)}</select></label>{historical && <button disabled={busy} onClick={() => void restore()}><RotateCcw size={15} /> Restore as new revision</button>}<a className={styles.download} href={`${apiBase}${appPath(selected.id)}/export?revision=${selected.revision}`}><Download size={15} /> Download ZIP</a><button aria-label="Delete application" title="Delete application" disabled={busy} onClick={() => void removeApp()}><Trash2 size={15} /></button></div></div>
        <div className={styles.tabs}><button className={panel === "editor" ? styles.activeTab : ""} onClick={() => setPanel("editor")}><Code2 size={15} /> Files & editor</button><button className={panel === "preview" ? styles.activeTab : ""} onClick={() => setPanel("preview")}><Eye size={15} /> Static preview</button></div>
        {panel === "editor" ? <div className={styles.editorGrid}><aside className={styles.files}><p className={styles.eyebrow}>SOURCE FILES</p>{selected.files.map(file => <button key={file.path} className={file.path === path ? styles.selectedFile : ""} disabled={busy} onClick={() => { if (canLeave()) { setPath(file.path); setEditor(file.content); } }}><FileCode2 size={14} /><span>{file.path}</span></button>)}{!historical && <form onSubmit={event => { event.preventDefault(); if (newPath.trim() && canLeave()) void save(newPath.trim(), ""); }}><label>New file<input aria-label="New file path" value={newPath} disabled={busy} onChange={event => setNewPath(event.target.value)} placeholder="docs/notes.md" maxLength={180} /></label><button type="submit" disabled={busy || !newPath.trim() || selected.files.some(file => file.path === newPath.trim())}><Plus size={14} /> Add file</button></form>}</aside><div className={styles.editor}><div className={styles.editorbar}><span>{path}{dirty ? " • Unsaved" : ""}</span><div><button aria-label="Delete selected file" title="Delete file" disabled={busy || historical || selected.files.length <= 1} onClick={() => void removeFile()}><Trash2 size={14} /></button><button className={styles.primary} disabled={busy || historical || !dirty} onClick={() => void save()}><Save size={14} /> Save revision</button></div></div><textarea className={styles.code} aria-label={`Source code for ${path}`} spellCheck={false} readOnly={historical || busy} value={editor} onChange={event => setEditor(event.target.value)} /><div className={styles.filemeta}><span>{historical ? "Read-only historical snapshot" : "Edits create an immutable snapshot • up to 25 revisions"}</span><span>{new TextEncoder().encode(editor).length.toLocaleString()} bytes</span></div></div></div> : <div className={styles.preview}><p><Eye size={15} /> {preview?.notice} The layout reflects the saved revision.</p><iframe title={`${selected.name} static preview`} srcDoc={preview?.html || ""} sandbox="" referrerPolicy="no-referrer" /></div>}
        <footer className={styles.provenance}><span>Source SHA-256 <code>{selected.sha256.slice(0, 20)}…</code></span><span>ZIP includes source hashes and exact revision. Run the exported tests after editing.</span></footer>
      </section>}
    </>}
    <footer className={styles.footer}>Medha Studio · Versioned source, visible scope, reproducible handoff</footer>
  </main>;
}
