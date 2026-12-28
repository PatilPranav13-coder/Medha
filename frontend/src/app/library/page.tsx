"use client";

import { ChangeEvent, FormEvent, useEffect, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { ArrowLeft, FileText, FolderOpen, Library, Plus, Puzzle, Search, Upload } from "lucide-react";
import { api, apiBase, ApiError, DocumentFile, Project } from "../../lib/api";
import { Kind, LibraryItem, originalPath, producerNames, supportedFiles } from "./types";
import { PluginPanel } from "./plugins";
import { Preview } from "./preview";
import "./library.css";

function ProjectFiles({ project, reply, clearReply }: { project: string; reply: string; clearReply: () => void }) {
  const [tab, setTab] = useState<"files" | "plugins">("files");
  const [search, setSearch] = useState("");
  const [kind, setKind] = useState<Kind | "all">("all");
  const [origin, setOrigin] = useState("all");
  const [page, setPage] = useState(0);
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<{ key: string; items: LibraryItem[]; has_more: boolean; error?: string } | null>(null);
  const [selected, setSelected] = useState<LibraryItem | null>(null);
  const [notice, setNotice] = useState("");
  const [replyTitle, setReplyTitle] = useState("Nivaru reply");
  const [savingReply, setSavingReply] = useState(false);
  const [uploading, setUploading] = useState(false);
  const key = JSON.stringify([search, kind, origin, page, revision]);
  const current = key === result?.key ? result : null;

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({ q: search, kind, origin, offset: String(page * 24), limit: "24" });
    const timer = window.setTimeout(() => {
      api<{ items: LibraryItem[]; has_more: boolean }>(`/api/projects/${project}/library?${params}`, { signal: controller.signal })
        .then(data => setResult({ ...data, key }))
        .catch(e => { if (!controller.signal.aborted) setResult({ items: [], has_more: false, key, error: e.message }); });
    }, search ? 160 : 0);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [project, search, origin, page, kind, key]);

  function saved(name: string) {
    setTab("files"); setSearch(""); setKind("all"); setOrigin("all"); setPage(0);
    setSelected(null); setNotice(`Saved ${name}.`); setRevision(n => n + 1);
  }

  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const data = new FormData(); data.append("file", file);
    setUploading(true); setNotice("");
    try {
      const doc = await api<DocumentFile>(`/api/projects/${project}/documents`, { method: "POST", body: data });
      saved(doc.filename);
    } catch (e) { setNotice(e instanceof Error ? e.message : "Upload failed."); }
    finally { setUploading(false); }
  }

  return <>
    {reply && <form className="lib-new project-form" onSubmit={async e => {
      e.preventDefault(); setSavingReply(true); setNotice("");
      try {
        const doc = await api<DocumentFile>(`/api/projects/${project}/library/replies/${encodeURIComponent(reply)}`, {
          method: "POST", body: JSON.stringify({ title: replyTitle.trim() }),
        });
        saved(doc.filename); clearReply();
      } catch (err) { setNotice(err instanceof Error ? err.message : "Could not save this reply."); }
      finally { setSavingReply(false); }
    }}><h2>Save chat reply</h2><label>Document title<input required maxLength={100} value={replyTitle} onChange={e => setReplyTitle(e.target.value)} /></label>
      <div className="library-actions"><button className="primary-button" disabled={savingReply || !replyTitle.trim()}>Save reply to project</button>
        <button className="secondary-button" type="button" disabled={savingReply} onClick={clearReply}>Cancel</button></div></form>}
    <div className="lib-toolbar">
      <div className="lib-tabs" aria-label="Library sections">
        <button aria-pressed={tab === "files"} onClick={() => setTab("files")}><Library size={16} />Files</button>
        <button aria-pressed={tab === "plugins"} onClick={() => setTab("plugins")}><Puzzle size={16} />Plugins</button>
      </div>
      <label className="primary-button lib-upload"><Upload size={15} />{uploading ? "Uploading…" : "Upload file"}
        <input aria-label="Upload file" type="file" accept={supportedFiles} disabled={uploading} onChange={e => void upload(e)} />
      </label>
    </div>
    {notice && <p className="lib-notice" role="status">{notice}</p>}
    {tab === "plugins" ? <PluginPanel project={project} onSaved={saved} /> : <>
      <div className="lib-filters">
        <label className="lib-search"><Search size={16} /><input aria-label="Search files" maxLength={160} value={search} placeholder="Search files" onChange={e => { setSearch(e.target.value); setSelected(null); setPage(0); }} /></label>
        <select aria-label="File type" value={kind} onChange={e => { setKind(e.target.value as Kind | "all"); setPage(0); setSelected(null); }}>
          <option value="all">All types</option><option value="image">Images</option><option value="document">Documents</option>
        </select>
        <select aria-label="File origin" value={origin} onChange={e => { setOrigin(e.target.value); setPage(0); setSelected(null); }}>
          <option value="all">All origins</option><option value="uploaded">Uploaded</option><option value="generated">Generated</option>
        </select>
      </div>
      {selected && <Preview key={selected.record_type + selected.id} project={project} item={selected} onClose={() => setSelected(null)} onDelete={() => {
        setSelected(null); setPage(0); setRevision(n => n + 1); setNotice("File deleted.");
      }} />}
      {!current ? <p role="status">Loading files…</p> : current.error ? <p role="alert">{current.error}</p> :
        !current.items.length ? <div className="lib-empty"><FolderOpen size={30} /><h2>{search || origin !== "all" || kind !== "all" ? "No matching files" : "No files in this project yet"}</h2>
          <p>{search || origin !== "all" || kind !== "all" ? "Change the search or filters to see more files." : "Upload an image or document, or open a plugin to create one."}</p></div> :
          <div className="lib-grid">{current.items.map(item => <button className="lib-card" key={item.record_type + item.id}
            aria-label={`Open ${item.name}`} aria-pressed={selected?.id === item.id} onClick={() => setSelected(item)}>
            <span className={`lib-thumb ${item.kind}`}>{item.kind === "image" && item.original_available
              ? <Image src={apiBase + originalPath(project, item)} alt="" unoptimized width={290} height={130} />
              : <><FileText size={28} strokeWidth={1.25} /><span>{item.extension.slice(1).toUpperCase()}</span></>}</span>
            <strong>{item.name}</strong><small>{producerNames[item.producer]} · {new Date(item.created_at).toLocaleDateString()}</small>
          </button>)}</div>}
      {(page > 0 || current?.has_more) && <div className="library-actions lib-pages">
        <button className="secondary-button" disabled={!page} onClick={() => { setSelected(null); setPage(p => p - 1); }}>Previous</button>
        <span>Page {page + 1}</span><button className="secondary-button" disabled={!current?.has_more} onClick={() => { setSelected(null); setPage(p => p + 1); }}>Next</button>
      </div>}
    </>}
  </>;
}

export default function LibraryPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState("");
  const [reply, setReply] = useState("");
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [auth, setAuth] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams(window.location.search);
    const requested = params.get("project");
    const theme = localStorage.getItem("medha-theme");
    if (theme === "dark" || theme === "light") document.documentElement.dataset.theme = theme;
    api<Project[]>("/api/projects", { signal: controller.signal }).then(items => {
      setProjects(items);
      setReply(params.get("reply") || "");
      const initial = items.find(p => p.id === requested)?.id || items[0]?.id || "";
      setProject(initial);
      if (requested && requested !== initial) setError("The requested project is unavailable.");
    }).catch(e => { if (!controller.signal.aborted) {
      setAuth(e instanceof ApiError && e.status === 401); setError(e.message);
    }}).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);

  function choose(id: string) {
    setProject(id); setError("");
    const params = new URLSearchParams({ project: id });
    if (reply) params.set("reply", reply);
    window.history.replaceState(null, "", "/library?" + params);
  }
  async function create(e: FormEvent) {
    e.preventDefault(); setBusy(true); setError("");
    try {
      const item = await api<Project>("/api/projects", { method: "POST", body: JSON.stringify({ name: name.trim() }) });
      setProjects(list => [item, ...list]); choose(item.id); setCreating(false); setName("");
    } catch (e) { setError(e instanceof Error ? e.message : "Could not create project."); }
    finally { setBusy(false); }
  }

  return <main className="lib-shell">
    <header><Link href="/" className="lib-back"><ArrowLeft size={15} />Workspace</Link>
      <h1>Project library</h1>
      <div className="lib-projects">{projects.length > 0 && <label>Project<select aria-label="Project" value={project} onChange={e => choose(e.target.value)}>{projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>}
        {!loading && !auth && <button className="secondary-button" onClick={() => setCreating(!creating)}><Plus size={15} />New project</button>}
      </div>
    </header>
    {creating && <form className="lib-new project-form" onSubmit={create}><label>Project name<input autoFocus required maxLength={120} value={name} onChange={e => setName(e.target.value)} /></label>
      <button className="primary-button" disabled={busy || !name.trim()}>Create project</button></form>}
    {error && <p role="alert">{error} {auth && <Link href="/">Sign in to Nivaru</Link>}</p>}
    {loading ? <p role="status">Loading projects…</p> : project ? <ProjectFiles project={project} key={project} reply={reply} clearReply={() => {
      setReply(""); window.history.replaceState(null, "", "/library?project=" + encodeURIComponent(project));
    }} /> :
      !auth && !error && <p>Create a project to keep your uploads and generated files together.</p>}
  </main>;
}
