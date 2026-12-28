"use client";

import Link from "next/link";
import { ArrowLeft, ArrowUpRight, Play, RefreshCw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, ApiError, type Project } from "@/lib/api";
import { allowedActions, taskPath, taskRequest, workflowLink, type Operation, type Receipt, type TaskDraft } from "@/lib/intelligence";
import { Examples, Intake } from "./intake";
import { Outcome, Plan, readable, reasonText, workflows } from "./receipt";
import styles from "./intelligence.module.css";

const emptyDraft: TaskDraft = { prompt: "", project_id: null, search_mode: "off", platforms: ["web"], tool_id: null, inputs: {} };

function failure(issue: unknown) {
  if (issue instanceof ApiError) {
    if (issue.status === 422) return "Check the request, project and Lab inputs before trying again.";
    if (issue.status === 404) return "This task or project is unavailable.";
    if (issue.status === 409) return "The task changed. Refresh its status before continuing.";
    if (issue.status === 429) return "Request limit reached. Try again later.";
  }
  return "Nivaru could not complete this request. Check your connection and try again.";
}

export default function IntelligencePage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [signedOut, setSignedOut] = useState(false);
  const [error, setError] = useState("");
  const [draft, setDraft] = useState<TaskDraft>(emptyDraft);
  const [receipt, setReceipt] = useState<Receipt | null>(null);
  const [busy, setBusy] = useState<Operation | null>(null);
  const [needsRefresh, setNeedsRefresh] = useState(false);
  const requests = useRef({ latest: 0 });
  const actions = allowedActions(receipt, draft.prompt);
  const link = receipt && workflowLink(receipt);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const session = requests.current;
    const params = new URLSearchParams(window.location.search);
    const theme = window.localStorage.getItem("medha-theme");
    if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
    async function load() {
      const items = await api<Project[]>("/api/projects", { signal });
      if (signal.aborted) return;
      setProjects(items);
      const id = params.get("task");
      if (id !== null) {
        const saved = await api<Receipt>(taskPath(id), { signal });
        if (!signal.aborted) setReceipt(saved);
      } else if (params.has("project")) {
        const project = items.find(item => item.id === params.get("project"));
        if (project) setDraft({ ...emptyDraft, project_id: project.id });
        else setError("The linked project is unavailable. Choose a project before planning.");
      }
    }
    load().catch(issue => {
      if (signal.aborted) return;
      if (issue instanceof ApiError && issue.status === 401) setSignedOut(true);
      else setError(failure(issue));
    }).finally(() => { if (!signal.aborted) setLoading(false); });
    return () => { controller.abort(); session.latest++; };
  }, []);

  async function perform(operation: Operation) {
    if (busy && !(busy === "dispatch" && operation === "cancel")) return;
    if (operation === "dispatch" && needsRefresh) return;
    const next = taskRequest(operation, draft, receipt);
    if (!next) return;
    // A cancellation can race a slow conversation. Only the newest response
    // should update the page, and only the server can confirm cancellation.
    const request = ++requests.current.latest;
    setBusy(operation); setError("");
    try {
      const result = await api<Receipt>(next.path, next.init);
      if (requests.current.latest !== request) return;
      setReceipt(result); setNeedsRefresh(false);
      // Restore only the owner-checked record on reload. The draft stays in memory.
      window.history.replaceState(null, "", "/intelligence?task=" + encodeURIComponent(result.id));
      if (operation === "preview") requestAnimationFrame(() => document.getElementById("workflow")?.focus());
    } catch (issue) {
      if (requests.current.latest !== request) return;
      if (issue instanceof ApiError && issue.status === 401) setSignedOut(true);
      else setError(failure(issue));
      if (operation === "dispatch" || operation === "cancel") setNeedsRefresh(true);
    } finally {
      if (requests.current.latest === request) setBusy(null);
    }
  }

  function edit(reset: boolean) {
    const project = receipt?.project_id ?? null;
    if (reset) setDraft({ ...emptyDraft, project_id: projects.find(item => item.id === project)?.id ?? null });
    setReceipt(null); setError(""); setNeedsRefresh(false);
    window.history.replaceState(null, "", "/intelligence");
    requestAnimationFrame(() => document.getElementById("request")?.focus());
  }

  const project = projects.find(item => item.id === receipt?.project_id);
  const planned = receipt?.status === "planned";
  const review = receipt?.status === "awaiting_approval";
  return <main className={styles.page}>
    <header>
      <Link className={styles.back} href="/"><ArrowLeft size={16} aria-hidden />Workspace</Link>
      <h1>Nivaru Intelligence</h1>
      <p>{receipt ? "Follow your task and review the evidence from its workflow." : "Describe a task and review the proposed workflow before you start."}</p>
    </header>
    {loading && <p role="status">Opening your workspace…</p>}
    {signedOut && <p role="alert"><Link href="/">Sign in to Nivaru</Link> to plan and follow your tasks.</p>}
    {error && <p className={styles.error} role="alert">{error}</p>}
    {!loading && !signedOut && <div className={styles.layout}>
      {!receipt ? <>
        <Intake projects={projects} draft={draft} busy={!!busy}
          change={update => setDraft(current => ({ ...current, ...update }))} submit={() => void perform("preview")} />
        <Examples disabled={!!busy || !!draft.prompt.trim()} choose={prompt => {
          setDraft(current => ({ ...current, prompt }));
          document.getElementById("request")?.focus();
        }} />
      </> : <>
        <article className={styles.panel}>
          <div className={styles.row}>
            <h2 id="workflow" tabIndex={-1}>{workflows[receipt.workflow]}</h2>
            <span className={styles.status} data-status={receipt.status} role="status">
              {busy === "dispatch" ? "Starting…" : busy === "cancel" ? "Cancelling…" : readable(receipt.status)}
            </span>
          </div>
          {receipt.reason && <p className={styles.notice}>{reasonText(receipt.reason)}</p>}
          {needsRefresh && <p role="alert">Refresh to check the saved result before trying again.</p>}
          {planned && !draft.prompt && <p>This plan was reopened without the original request. Cancel the plan and preview the request again to start it.</p>}
          {review && <p>Review the exact proposal in its workflow. Approval is required there before work can continue.</p>}
          {planned && <Plan receipt={receipt} />}
          <div className={styles.actions}>
            {actions.dispatch && <button className="primary-button" disabled={!!busy || needsRefresh} onClick={() => void perform("dispatch")}>
              <Play size={14} aria-hidden />Start task</button>}
            {link && <Link className="primary-button" target="_blank" rel="noopener noreferrer" href={link.href}>
              {review ? "Review in " : "Open "}{link.name}<ArrowUpRight size={16} aria-hidden /><span className="visually-hidden"> (new tab)</span></Link>}
            <button className="secondary-button" disabled={!!busy} onClick={() => void perform("refresh")}>
              <RefreshCw size={14} aria-hidden />{busy === "refresh" ? "Refreshing…" : "Refresh"}</button>
            {actions.cancel && <button className="secondary-button" disabled={!!busy && busy !== "dispatch"} onClick={() => void perform("cancel")}>
              {planned && !busy ? "Cancel plan" : "Cancel task"}</button>}
          </div>
          {!planned && <>
            {(receipt.run_id || (receipt.status !== "blocked" && receipt.status !== "unsupported")) && <Outcome receipt={receipt} />}
            <Plan receipt={receipt} />
          </>}
        </article>
        <aside className={styles.summary}>
          <h2>Task details</h2>
          {draft.prompt && <p className={styles.answer}>{draft.prompt}</p>}
          <dl className={styles.facts}>
            <div><dt>Project</dt><dd>{project?.name ?? (receipt.project_id ? "Unavailable" : "No project")}</dd></div>
            <div><dt>Public search</dt><dd>{receipt.search_mode}</dd></div>
            <div><dt>Task ID</dt><dd><code>{receipt.id}</code></dd></div>
          </dl>
          {receipt.tool_id && draft.tool_id && <dl className={styles.facts}>{Object.entries(draft.inputs).map(([key, value]) =>
            <div key={key}><dt>{readable(key)}</dt><dd>{value}</dd></div>)}</dl>}
          <div className={styles.actions}>
            {!actions.cancel && receipt.status !== "running" && draft.prompt && <button className="secondary-button" disabled={!!busy} onClick={() => edit(false)}>Edit request</button>}
            {!planned && <button className="secondary-button" disabled={!!busy} onClick={() => edit(true)}>New task</button>}
          </div>
        </aside>
      </>}
    </div>}
  </main>;
}
