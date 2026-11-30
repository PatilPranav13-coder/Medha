"use client";

import Link from "next/link";
import { type FormEvent, useCallback, useEffect, useState } from "react";
import { api, ApiError, type ModelCatalog, type Project } from "@/lib/api";
import { getAgentRun, getAgentTools, type AgentRun } from "@/lib/agent";
import { parseAcceptanceCriteria } from "@/lib/agent-events";
import { buildToolPermissions, retainAvailableTools, selectTool, supportsPreapproval, toolRisks, type AgentTool, type ToolPermissions } from "@/lib/agent-tools";
import { RunConsole } from "@/components/agent-run-console";
import styles from "./agent.module.css";

const failure = (issue: unknown) => issue instanceof Error ? issue.message : "The request could not be completed.";
const title = (value: string) => value.replaceAll("_", " ");
const criteriaHelp = "Supported verifiers: tests_pass, numeric_check, citation_check, schema_check, consistency_check, code_review_check. Each item needs description, verifier, and arguments.";
const riskLabels = { read: "Read data", write: "Change files and memory", execute: "Run code and computations", network: "Use external services" };

function ToolSelection({ catalog, permissions, busy, onChange }: { catalog: AgentTool[]; permissions: ToolPermissions; busy: boolean; onChange: (value: ToolPermissions) => void }) {
  const preapprovalTools = catalog.filter((tool) => permissions.tool_allowlist.includes(tool.name) && supportsPreapproval(tool));
  return <details className={styles.disclosure}>
    <summary>Tools for this run ({permissions.tool_allowlist.length || "none"} selected)</summary>
    <p id="tool-selection-help" className={styles.hint}>Only selected tools are allowed. No tools are selected by default. Unavailable tools cannot be added to this run.</p>
    {catalog.length ? toolRisks.map((risk) => {
      const tools = catalog.filter((tool) => tool.risk === risk);
      return tools.length > 0 && <fieldset key={risk} className={styles.toolGroup} disabled={busy} aria-describedby="tool-selection-help">
        <legend>{riskLabels[risk]}</legend>
        {tools.map((tool) => <div key={tool.name} className={styles.toolRow} data-unavailable={!tool.available}>
          <label className={styles.toolChoice}>
            <input type="checkbox" checked={permissions.tool_allowlist.includes(tool.name)} disabled={!tool.available} aria-describedby={`tool-description-${tool.name}`} onChange={(event) => onChange(selectTool(permissions, tool.name, event.target.checked, catalog))} />
            <span>{title(tool.name)}{!tool.available && <small>Unavailable</small>}</span>
          </label>
          <p id={`tool-description-${tool.name}`} className={styles.hint}>{tool.description}</p>
        </div>)}
      </fieldset>;
    }) : <p className={styles.hint}>No tools are available for your account. You can create a run without tools.</p>}
    <fieldset className={styles.toolGroup} disabled={busy} aria-describedby="tool-preapproval-help">
      <legend>Optional preapproval</legend>
      <p id="tool-preapproval-help" className={styles.hint}>Execution and network actions ask for approval by default. Preapproval lets a selected tool run without asking while its context is trusted. Once the run reads untrusted content, higher-risk actions still require your approval of the exact action and inputs.</p>
      {preapprovalTools.length ? preapprovalTools.map((tool) => <label key={tool.name} className={styles.toolChoice}>
        <input type="checkbox" checked={permissions.preapproved_tools.includes(tool.name)} onChange={(event) => onChange(buildToolPermissions(permissions.tool_allowlist, event.target.checked ? [...permissions.preapproved_tools, tool.name] : permissions.preapproved_tools.filter((name) => name !== tool.name), catalog))} />
        <span>Preapprove {title(tool.name)}</span>
      </label>) : <p className={styles.hint}>Select an execution or network tool above to make preapproval available.</p>}
    </fieldset>
  </details>;
}

export default function AgentPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [runs, setRuns] = useState<AgentRun[]>([]);
  const [tools, setTools] = useState<AgentTool[]>([]);
  const [permissions, setPermissions] = useState<ToolPermissions>({ tool_allowlist: [], preapproved_tools: [] });
  const [selected, setSelected] = useState("");
  const [status, setStatus] = useState<"loading" | "ready" | "disabled" | "signed-out" | "error">("loading");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [goal, setGoal] = useState("");
  const [projectId, setProjectId] = useState("");
  const [taskType, setTaskType] = useState("research");
  const [criteria, setCriteria] = useState("[]");
  const [maxTokens, setMaxTokens] = useState("50000");
  const [maxCost, setMaxCost] = useState("1");
  const [maxSteps, setMaxSteps] = useState("40");
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const [catalog, items] = await Promise.all([api<ModelCatalog>("/api/models", { signal: controller.signal }), api<Project[]>("/api/projects", { signal: controller.signal })]);
        if (controller.signal.aborted) return;
        setProjects(items);
        if (!catalog.gateway?.enabled) { setStatus("disabled"); return; }
        const [records, availableTools] = await Promise.all([api<{ runs: AgentRun[] }>("/api/agent/runs", { signal: controller.signal }), getAgentTools(controller.signal)]);
        if (controller.signal.aborted) return;
        const requested = new URLSearchParams(window.location.search).get("run");
        if (requested && !records.runs.some((run) => run.id === requested)) {
          records.runs.unshift(await getAgentRun(requested, controller.signal));
        }
        if (controller.signal.aborted) return;
        setTools(availableTools); setPermissions((current) => retainAvailableTools(current, availableTools));
        setRuns(records.runs); setSelected((current) => records.runs.some((run) => run.id === current) ? current : requested ?? records.runs[0]?.id ?? ""); setStatus("ready"); setError("");
      } catch (issue) {
        if (!controller.signal.aborted) { setError(failure(issue)); setStatus(issue instanceof ApiError && issue.status === 401 ? "signed-out" : "error"); }
      }
    }
    void load();
    return () => controller.abort();
  }, [refresh]);

  const updateRun = useCallback((run: AgentRun) => setRuns((current) => current.map((item) => item.id === run.id ? run : item)), []);
  async function create(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      if (!goal.trim()) throw new Error("Enter a goal for this run.");
      const allowedTools = buildToolPermissions(permissions.tool_allowlist, permissions.preapproved_tools, tools);
      const created = await api<AgentRun>("/api/agent/runs", { method: "POST", body: JSON.stringify({ goal: goal.trim(), project_id: projectId || null, task_type: taskType, acceptance_criteria: parseAcceptanceCriteria(criteria), ...allowedTools, bounds: { max_tokens: Number(maxTokens), max_cost_usd: maxCost, max_steps: Number(maxSteps) } }) });
      setRuns((current) => [created, ...current]); setSelected(created.id); setGoal(""); setPermissions({ tool_allowlist: [], preapproved_tools: [] });
    } catch (issue) { setError(failure(issue)); }
    finally { setBusy(false); }
  }
  const active = runs.find((run) => run.id === selected);
  return <main className={styles.shell}>
    <header className={styles.nav}><Link href="/">← Medha workspace</Link><Link href="/reproduce">Reproduce a result →</Link><span>MEDHA / AGENT RUNS</span></header>
    <section className={styles.intro}><p className={styles.eyebrow}>Research and engineering</p><h1>A task. A plan. A record.</h1><p>Set a goal, review the plan, and follow the work with its budgets, approvals, and verification evidence.</p></section>
    {status === "loading" && <p role="status">Loading your private runs…</p>}
    {status === "signed-out" && <section className={styles.empty}><h2>Sign in to see your agent runs.</h2><p>Your runs and project context are private to your account.</p><Link href="/">Open workspace to sign in →</Link></section>}
    {status === "disabled" && <section className={styles.empty}><h2>Agent runs are not enabled.</h2><p>This workspace has not enabled the agent harness yet.</p><Link href="/">Return to workspace →</Link></section>}
    {status === "error" && <section className={styles.empty}><p role="alert" className={styles.error}>{error}</p><button className={styles.secondary} onClick={() => setRefresh((value) => value + 1)}>Try again</button></section>}
    {status === "ready" && <div className={styles.layout}>
      <aside className={styles.sidebar}>
        <section className={styles.planner} aria-labelledby="new-run-title"><h2 id="new-run-title">Start a run</h2><form onSubmit={create}>
          <label>Goal<textarea required maxLength={12000} rows={5} placeholder="Describe the result you need and the evidence that would make it useful." value={goal} onChange={(event) => setGoal(event.target.value)} /></label>
          <label>Project<select value={projectId} onChange={(event) => setProjectId(event.target.value)}><option value="">No project</option>{projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></label>
          <label>Task type<select value={taskType} onChange={(event) => setTaskType(event.target.value)}><option value="research">Research</option><option value="code">Coding</option></select></label>
          <details className={styles.disclosure}><summary>Acceptance criteria</summary><label>Criteria and verifiers (JSON)<textarea rows={8} maxLength={350000} value={criteria} onChange={(event) => setCriteria(event.target.value)} className={styles.codeInput} aria-describedby="new-criteria-help" spellCheck={false} /></label><p id="new-criteria-help" className={styles.hint}>Leave [] for Medha to propose criteria. You will review them before the run continues. {criteriaHelp}</p></details>
          <ToolSelection catalog={tools} permissions={permissions} busy={busy} onChange={setPermissions} />
          <details className={styles.disclosure}><summary>Run limits</summary><div className={styles.limits}><label>Maximum tokens<input required type="number" min={1} max={1000000} step={1} value={maxTokens} onChange={(event) => setMaxTokens(event.target.value)} /></label><label>Maximum estimated cost (USD)<input required type="number" min={0} max={1000} step="0.001" value={maxCost} onChange={(event) => setMaxCost(event.target.value)} /></label><label>Maximum steps<input required type="number" min={2} max={200} step={1} value={maxSteps} onChange={(event) => setMaxSteps(event.target.value)} /></label></div><p className={styles.hint}>Your account and workspace allowances can impose lower limits.</p></details>
          {error && <p role="alert" className={styles.error}>{error}</p>}
          <button className={styles.primary} disabled={busy}>{busy ? "Creating run…" : "Create run →"}</button>
          <p className={styles.hint}>Planning uses the run budget. You review the proposed plan before actions begin.</p>
        </form></section>
        <section className={styles.history} aria-labelledby="history-title"><div className={styles.sectionHead}><h2 id="history-title">Your runs</h2><button className={styles.textButton} disabled={busy} onClick={() => setRefresh((value) => value + 1)}>Refresh list</button></div>
          {runs.length ? <ul>{runs.map((run) => <li key={run.id}><button className={styles.runItem} aria-pressed={selected === run.id} disabled={busy} onClick={() => setSelected(run.id)}><strong>{run.goal}</strong><span>{title(run.state)} · {new Date(run.created_at).toLocaleDateString()}</span></button></li>)}</ul> : <p className={styles.hint}>Your saved runs will appear here.</p>}
          {runs.length >= 50 && <p className={styles.hint}>Showing your 50 most recent runs.</p>}
        </section>
      </aside>
      <div className={styles.mainColumn}>{active ? <RunConsole key={active.id} initialRun={active} onUpdate={updateRun} /> : <section className={styles.empty}><p className={styles.eyebrow}>Ready when you are</p><h2>Make the outcome concrete.</h2><p>Create a run with a clear goal. Medha will propose a plan and checks for your review. Each step and its result will be recorded here.</p></section>}</div>
    </div>}
  </main>;
}
