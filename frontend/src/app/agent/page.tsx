"use client";

import Link from "next/link";
import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type ModelCatalog, type Project } from "@/lib/api";
import { getAgentRun, getAgentTools, isIdleRun, isTerminalRun, readAgentEvents, runUrl, waitForReconnect, type AgentRun } from "@/lib/agent";
import { approvalActionPreview, parseAcceptanceCriteria, reportVerificationLabel, type AcceptanceCriterion, type AgentEvent } from "@/lib/agent-events";
import { buildToolPermissions, retainAvailableTools, selectTool, supportsPreapproval, toolRisks, type AgentTool, type ToolPermissions } from "@/lib/agent-tools";
import styles from "./agent.module.css";

const failure = (issue: unknown) => issue instanceof Error ? issue.message : "The request could not be completed.";
const title = (value: string) => value.replaceAll("_", " ");
const number = (value: number) => new Intl.NumberFormat("en", { maximumFractionDigits: 0 }).format(value);
const dollars = (value: number | string) => new Intl.NumberFormat("en", { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 5 }).format(Number(value));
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

function SavedPermissions({ run }: { run: AgentRun }) {
  const permissions = run.permissions;
  return <details className={styles.disclosure}>
    <summary>Saved tool permissions{permissions?.tainted ? " · additional approval required" : ""}</summary>
    {permissions ? <>
      <dl className={styles.permissionList}>
        <dt>Allowed tools</dt><dd>{permissions.tool_allowlist.length ? permissions.tool_allowlist.map((name) => <code key={name}>{name}</code>) : "None"}</dd>
        <dt>Preapproved tools</dt><dd>{permissions.preapproved_tools.length ? permissions.preapproved_tools.map((name) => <code key={name}>{name}</code>) : "None"}</dd>
      </dl>
      <p className={styles.hint}>{permissions.tainted ? "This run has read untrusted content. Higher-risk actions require your approval of the exact action and inputs, including preapproved tools." : "This run has not recorded untrusted content. If it does, higher-risk actions will require approval even when preapproved."}</p>
      <p className={styles.hint}>These permissions were saved when the run was created.</p>
    </> : <p className={styles.hint}>Tool permissions are not included in this saved run.</p>}
  </details>;
}

function Approval({ run, busy, approve }: { run: AgentRun; busy: boolean; approve: (criteria?: AcceptanceCriterion[]) => Promise<void> }) {
  const pending = run.pending_approval!;
  const proposal = pending.action.acceptance_criteria ?? run.acceptance_criteria;
  const [criteria, setCriteria] = useState(JSON.stringify(proposal, null, 2));
  const [reviewed, setReviewed] = useState(false);
  const [error, setError] = useState("");
  const action = approvalActionPreview(pending.action);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    if (!reviewed || action === null) return;
    try { await approve(pending.kind === "plan" ? parseAcceptanceCriteria(criteria, false) : undefined); }
    catch (issue) { setError(failure(issue)); }
  }
  return <section className={styles.approval} aria-labelledby="approval-title">
    <div className={styles.sectionHead}><h3 id="approval-title">Review {pending.kind === "plan" ? "the plan" : "the proposed action"}</h3><span className={styles.badge}>Awaiting your approval</span></div>
    <p>The run is waiting. Review the exact proposal before allowing it to continue.</p>
    {action === null ? <p role="alert" className={styles.error}>This proposal contains internal model state and cannot be approved here. Refresh the run to load a valid proposal.</p> : <pre className={styles.code} aria-label="Exact proposed action">{action}</pre>}
    <p className={styles.hash}>Approval hash <code>{pending.approval_hash}</code></p>
    <form onSubmit={submit}>
      {pending.kind === "plan" && <label>Acceptance criteria and verifiers (JSON)
        <textarea rows={10} maxLength={350000} value={criteria} onChange={(event) => { setCriteria(event.target.value); setReviewed(false); }} className={styles.codeInput} aria-describedby="approval-criteria-help" spellCheck={false} />
        <span id="approval-criteria-help" className={styles.hint}>You can edit these criteria before approving. At least one is required. {criteriaHelp}</span>
      </label>}
      <label className={styles.checkbox}><input type="checkbox" checked={reviewed} onChange={(event) => setReviewed(event.target.checked)} />
        <span>I reviewed this proposal{pending.kind === "plan" ? " and its acceptance criteria" : " and its inputs"}.</span>
      </label>
      {error && <p role="alert" className={styles.error}>{error}</p>}
      <button className={styles.primary} disabled={busy || !reviewed || action === null}>{busy ? "Saving approval…" : "Approve and continue"}</button>
    </form>
  </section>;
}

function Verification({ report }: { report: NonNullable<AgentRun["final_report"]> }) {
  const summary = report.verification;
  const label = reportVerificationLabel(summary.status, summary.checks);
  return <section className={styles.report} aria-labelledby="report-title">
    <div className={styles.sectionHead}><h3 id="report-title">Final report</h3><span className={styles.badge} data-good={label === "Passed the listed checks"}>{label}</span></div>
    <div className={styles.reportText}>{report.text || "No final answer was produced."}</div>
    <h4>Verification summary</h4>
    <p className={styles.hint}>This status covers the recorded checks below. Any other claims remain unverified.</p>
    {summary.checks.length ? <ul className={styles.checks}>{summary.checks.map((check, index) => {
      const record = typeof check === "object" && check !== null ? check as Record<string, unknown> : {};
      const name = typeof record.verifier === "string" ? title(record.verifier) : `Check ${index + 1}`;
      const status = typeof (record.status ?? record.result) === "string" ? String(record.status ?? record.result) : "inconclusive";
      const detail = typeof record.summary === "string" ? record.summary : typeof record.reason === "string" ? record.reason : "";
      return <li key={index}><strong>{name}</strong><span className={styles.badge}>{title(status)}</span>{detail && <p>{detail}</p>}</li>;
    })}</ul> : <p className={styles.hint}>No passing verification records are available.</p>}
    {summary.limitations.length > 0 && <><h4>Limitations</h4><ul className={styles.limitations}>{summary.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
  </section>;
}

function RunConsole({ initialRun, onUpdate }: { initialRun: AgentRun; onUpdate: (run: AgentRun) => void }) {
  const runId = initialRun.id;
  const [run, setRun] = useState(initialRun);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [connection, setConnection] = useState("Loading run…");
  const [streamError, setStreamError] = useState("");
  const [liveText, setLiveText] = useState("");
  const [revision, setRevision] = useState(0);
  const cursor = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    let refreshTimer: ReturnType<typeof setTimeout> | undefined;
    let refreshInFlight = false;
    const accept = (value: AgentRun) => {
      if (controller.signal.aborted) return;
      setRun(value); onUpdate(value);
    };
    const refresh = async () => {
      if (refreshInFlight || controller.signal.aborted) return;
      refreshInFlight = true;
      try { accept(await getAgentRun(runId, controller.signal)); }
      catch (issue) { if (!controller.signal.aborted) setStreamError(failure(issue)); }
      finally { refreshInFlight = false; }
    };
    const onEvent = (event: AgentEvent) => {
      cursor.current = event.id;
      if (event.type === "error" && ["session_expired", "agent_disabled", "run_unavailable", "invalid_event"].includes(String(event.data.code))) {
        throw new ApiError(event.data.code === "session_expired" ? "Your session expired. Sign in again to reconnect." : "The run stream is no longer available. Refresh to check its current state.", event.data.code === "session_expired" ? 401 : 404);
      }
      if (event.type === "text_delta" && typeof event.data.text === "string") {
        const text = event.data.text;
        setLiveText((previous) => (previous + text).slice(-262144));
      } else if (!refreshTimer) {
        refreshTimer = setTimeout(() => { refreshTimer = undefined; void refresh(); }, 400);
      }
    };
    async function watch() {
      let failures = 0;
      while (!controller.signal.aborted) {
        try {
          const current = await getAgentRun(runId, controller.signal);
          accept(current);
          if (isIdleRun(current.state)) { setConnection(current.state === "waiting_approval" ? "Waiting for approval" : current.state === "paused" ? "Paused" : "Run finished"); return; }
          setConnection("Live updates connected"); setStreamError("");
          const openedAt = Date.now();
          const result = await readAgentEvents(runId, cursor.current, onEvent, controller.signal);
          cursor.current = result.cursor;
          const latest = await getAgentRun(runId, controller.signal);
          accept(latest);
          if (isIdleRun(latest.state)) { setConnection(latest.state === "waiting_approval" ? "Waiting for approval" : latest.state === "paused" ? "Paused" : "Run finished"); return; }
          if (Date.now() - openedAt < 1000) throw new Error("The live connection closed unexpectedly.");
          failures = 0;
          setConnection("Reconnecting…");
          await waitForReconnect(1000, controller.signal);
        } catch (issue) {
          if (controller.signal.aborted) return;
          failures += 1;
          setStreamError(failure(issue));
          if (failures >= 3 || (issue instanceof ApiError && [401, 403, 404, 429].includes(issue.status))) { setConnection("Live updates disconnected"); return; }
          setConnection("Reconnecting…");
          try { await waitForReconnect(2000 * failures, controller.signal); } catch { return; }
        }
      }
    }
    void watch();
    return () => { controller.abort(); if (refreshTimer) clearTimeout(refreshTimer); };
  }, [runId, revision, onUpdate]);

  async function act(action: "pause" | "resume" | "cancel" | "approve", criteria?: AcceptanceCriterion[]) {
    setBusy(true); setError("");
    try {
      const body = action === "approve" ? { approval_hash: run.pending_approval?.approval_hash, ...(criteria ? { acceptance_criteria: criteria } : {}) } : {};
      const updated = await api<AgentRun>(`${runUrl(runId)}/${action}`, { method: "POST", body: JSON.stringify(body) });
      setRun(updated); onUpdate(updated); setRevision((value) => value + 1);
    } catch (issue) { setError(failure(issue)); if (action === "approve") throw issue; }
    finally { setBusy(false); }
  }
  const steps = run.steps ?? [];
  const cost = Number(run.usage.cost_usd);
  const costLimit = Number(run.bounds.max_cost_usd);
  const terminal = isTerminalRun(run.state);
  return <article className={styles.console} aria-labelledby="run-title">
    <div className={styles.sectionHead}><p className={styles.eyebrow}>Run {run.id.slice(0, 8)}</p><span className={styles.badge} data-state={run.state}>{title(run.state)}</span></div>
    <h2 id="run-title">{run.goal}</h2>
    <p className={styles.hint}>Created {new Date(run.created_at).toLocaleString()}</p>
    <div className={styles.budgets} aria-label="Run budgets">
      <div><label htmlFor="token-budget">Tokens <strong>{number(run.usage.tokens)} / {number(run.bounds.max_tokens)}</strong></label><progress id="token-budget" max={run.bounds.max_tokens} value={Math.min(run.usage.tokens, run.bounds.max_tokens)} /></div>
      <div><label htmlFor="cost-budget">Estimated cost <strong>{dollars(cost)} / {dollars(costLimit)}</strong></label><progress id="cost-budget" max={costLimit || 1} value={Math.min(cost, costLimit || 1)} /></div>
      <p className={styles.hint}>Includes reserved usage. Limits: {run.bounds.max_steps} steps · {number(run.bounds.max_seconds)} seconds · {run.bounds.max_repairs} repairs.</p>
    </div>
    <div className={styles.actions}>
      {run.state === "paused" ? <button className={styles.secondary} disabled={busy} onClick={() => void act("resume")}>Resume run</button> : !terminal && <button className={styles.secondary} disabled={busy} onClick={() => void act("pause")}>Pause run</button>}
      {!terminal && <button className={styles.danger} disabled={busy} onClick={() => void act("cancel")}>Cancel run</button>}
      <button className={styles.secondary} disabled={busy} onClick={() => setRevision((value) => value + 1)}>Refresh / reconnect</button>
    </div>
    <p className={styles.connection} role="status">{busy ? "Saving your action…" : connection}</p>
    {error && <p role="alert" className={styles.error}>{error}</p>}
    {streamError && <p role="alert" className={styles.error}>{streamError} Your saved run remains available. <Link href="/">Open workspace</Link></p>}
    {run.state === "waiting_approval" && run.pending_approval && <Approval key={run.pending_approval.approval_hash} run={run} busy={busy} approve={(criteria) => act("approve", criteria)} />}
    {run.acceptance_criteria.length > 0 && <details className={styles.disclosure}><summary>Acceptance criteria and checks ({run.acceptance_criteria.length})</summary><ol>{run.acceptance_criteria.map((criterion, index) => <li key={index}>{criterion.description}<small>{title(criterion.verifier)}</small></li>)}</ol></details>}
    <SavedPermissions run={run} />
    <section className={styles.timeline} aria-labelledby="timeline-title"><div className={styles.sectionHead}><h3 id="timeline-title">Step timeline</h3><span className={styles.hint}>{steps.length} recorded</span></div>
      {steps.length ? <ol>{steps.map((step) => <li key={step.id} data-status={step.status}><span className={styles.stepNumber}>{step.sequence}</span><div><strong>{title(step.type)}</strong><small>{title(step.status)} · {new Date(step.created_at).toLocaleTimeString()}</small><details><summary>Record hashes</summary><p className={styles.hash}>Input <code>{step.input_hash || "Pending"}</code><br />Output <code>{step.output_hash || "Pending"}</code></p></details></div></li>)}</ol> : <p className={styles.hint}>The first step will appear when a worker starts the run.</p>}
    </section>
    {run.final_report ? <Verification report={run.final_report} /> : run.partial_report && <section className={styles.report}><div className={styles.sectionHead}><h3>Saved partial report</h3><span className={styles.badge}>Unverified</span></div><div className={styles.reportText}>{run.partial_report}</div></section>}
    {liveText && <details className={styles.disclosure} open={!run.final_report && !run.partial_report}><summary>Streamed working output — unverified</summary><p className={styles.hint}>Working output may be revised. The report above is the saved result.</p><pre className={styles.output}>{liveText}</pre></details>}
  </article>;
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
        setTools(availableTools); setPermissions((current) => retainAvailableTools(current, availableTools));
        setRuns(records.runs); setSelected((current) => records.runs.some((run) => run.id === current) ? current : records.runs[0]?.id ?? ""); setStatus("ready"); setError("");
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
    <header className={styles.nav}><Link href="/">← Medha workspace</Link><span>MEDHA / AGENT RUNS</span></header>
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
