"use client";

import Link from "next/link";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { getAgentRun, isIdleRun, isTerminalRun, readAgentEvents, runUrl, waitForReconnect, type AgentRun } from "@/lib/agent";
import { approvalActionPreview, canEditApprovalCriteria, parseEditableApprovalCriteria, reportVerificationLabel, verificationCheckDetails, type AcceptanceCriterion, type AgentEvent } from "@/lib/agent-events";
import styles from "@/app/agent/agent.module.css";

const failure = (issue: unknown) => issue instanceof Error ? issue.message : "The request could not be completed.";
const title = (value: string) => value.replaceAll("_", " ");
const number = (value: number) => new Intl.NumberFormat("en", { maximumFractionDigits: 0 }).format(value);
const dollars = (value: number | string) => new Intl.NumberFormat("en", { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 5 }).format(Number(value));
const criteriaHelp = "Supported verifiers: tests_pass, numeric_check, citation_check, schema_check, consistency_check, code_review_check. Each item needs description, verifier, and arguments.";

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

function Approval({ run, busy, approve, editableCriteria }: { run: AgentRun; busy: boolean; approve: (criteria?: AcceptanceCriterion[]) => Promise<void>; editableCriteria: boolean }) {
  const pending = run.pending_approval!;
  const proposal = pending.action.acceptance_criteria ?? run.acceptance_criteria;
  const canEdit = canEditApprovalCriteria(run.acceptance_criteria, pending.action.acceptance_criteria, editableCriteria);
  const [criteria, setCriteria] = useState(JSON.stringify(proposal, null, 2));
  const [reviewed, setReviewed] = useState(false);
  const [error, setError] = useState("");
  const action = approvalActionPreview(pending.action);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    if (!reviewed || action === null) return;
    try { await approve(pending.kind === "plan" ? parseEditableApprovalCriteria(criteria, run.acceptance_criteria, pending.action.acceptance_criteria, editableCriteria) : undefined); }
    catch (issue) { setError(failure(issue)); }
  }
  return <section className={styles.approval} aria-labelledby="approval-title">
    <div className={styles.sectionHead}><h3 id="approval-title">Review {pending.kind === "plan" ? "the plan" : "the proposed action"}</h3><span className={styles.badge}>Awaiting your approval</span></div>
    <p>The run is waiting. Review the exact proposal before allowing it to continue.</p>
    {action === null ? <p role="alert" className={styles.error}>This proposal contains internal model state and cannot be approved here. Refresh the run to load a valid proposal.</p> : <pre className={styles.code} aria-label="Exact proposed action">{action}</pre>}
    <p className={styles.hash}>Approval hash <code>{pending.approval_hash}</code></p>
    <form onSubmit={submit}>
      {pending.kind === "plan" && <label>Acceptance criteria and verifiers (JSON)
        <textarea readOnly={!canEdit} rows={10} maxLength={350000} value={criteria} onChange={(event) => { setCriteria(event.target.value); setReviewed(false); }} className={styles.codeInput} aria-describedby="approval-criteria-help" spellCheck={false} />
        <span id="approval-criteria-help" className={styles.hint}>{canEdit ? `You can edit these criteria before approving. At least one is required. ${criteriaHelp}` : "The paper, dataset and required checks are fixed for this reproduction. Create a new run to change them."}</span>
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
      const { name, status, detail, assurance } = verificationCheckDetails(check, index);
      return <li key={index}><strong>{name}</strong><span className={styles.badge}>{assurance}</span><span className={styles.badge}>{title(status)}</span>{detail && <p>{detail}</p>}</li>;
    })}</ul> : <p className={styles.hint}>No passing verification records are available.</p>}
    {summary.limitations.length > 0 && <><h4>Limitations</h4><ul className={styles.limitations}>{summary.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
  </section>;
}

export function RunConsole({ initialRun, onUpdate, editableCriteria = true }: { initialRun: AgentRun; onUpdate: (run: AgentRun) => void; editableCriteria?: boolean }) {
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
  return <div className={`${styles.shell} ${styles.embedded}`}><article className={styles.console} aria-labelledby="run-title">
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
    {run.state === "waiting_approval" && run.pending_approval && <Approval key={run.pending_approval.approval_hash} run={run} busy={busy} approve={(criteria) => act("approve", criteria)} editableCriteria={editableCriteria} />}
    {run.acceptance_criteria.length > 0 && <details className={styles.disclosure}><summary>Acceptance criteria and checks ({run.acceptance_criteria.length})</summary><ol>{run.acceptance_criteria.map((criterion, index) => <li key={index}>{criterion.description}<small>{title(criterion.verifier)}</small></li>)}</ol></details>}
    <SavedPermissions run={run} />
    <section className={styles.timeline} aria-labelledby="timeline-title"><div className={styles.sectionHead}><h3 id="timeline-title">Step timeline</h3><span className={styles.hint}>{steps.length} recorded</span></div>
      {steps.length ? <ol>{steps.map((step) => <li key={step.id} data-status={step.status}><span className={styles.stepNumber}>{step.sequence}</span><div><strong>{title(step.type)}</strong><small>{title(step.status)} · {new Date(step.created_at).toLocaleTimeString()}</small><details><summary>Record hashes</summary><p className={styles.hash}>Input <code>{step.input_hash || "Pending"}</code><br />Output <code>{step.output_hash || "Pending"}</code></p></details></div></li>)}</ol> : <p className={styles.hint}>The first step will appear when a worker starts the run.</p>}
    </section>
    {run.final_report ? <Verification report={run.final_report} /> : run.partial_report && <section className={styles.report}><div className={styles.sectionHead}><h3>Saved partial report</h3><span className={styles.badge}>Unverified</span></div><div className={styles.reportText}>{run.partial_report}</div></section>}
    {liveText && <details className={styles.disclosure} open={!run.final_report && !run.partial_report}><summary>Streamed working output — unverified</summary><p className={styles.hint}>Working output may be revised. The report above is the saved result.</p><pre className={styles.output}>{liveText}</pre></details>}
  </article></div>;
}
