"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { api, apiBase, ApiError, DocumentFile, Project } from "@/lib/api";
import styles from "./lab.module.css";

type ToolId = "brayton_sweep" | "csv_summary" | "linear_regression" | "decay_ode" | "formula_sweep";
type Tool = { id: ToolId; name: string; description: string; limitations: string[]; evidence_level: string };
type Run = {
  id: string; project_id: string; parent_run_id: string | null; objective: string; hypothesis: string; protocol: string;
  variables: Record<string, string>; assumptions: string[]; tool_id: ToolId; tool_version: string; tool_source_hash: string;
  inputs: Record<string, string | number>; source: Record<string, string>; input_hash: string; result_hash: string | null;
  status: "pending_review" | "approved" | "running" | "completed" | "failed"; evidence_level: string;
  steps: { id: string; label: string; status: string; depends_on: string[] }[];
  events: { action: string; at: string }[]; elapsed_ms: number | null; created_at: string; approved_at: string | null;
  environment: Record<string, string>; error_code: string | null;
  result: { metrics: Record<string, number | null>; method: string; warnings: string[];
    mean_interval_95?: number[] | null; series?: Record<string, number>[]; series_truncated?: boolean;
    cases?: { parameters: Record<string, number>; outputs: Record<string, number>; checks: { name: string; left: number; right: number; passed: boolean }[] }[];
    verification: { passed: boolean; checks: string[] }; references?: { title: string; url: string }[] } | null;
};
type Comparison = { identical_results: boolean; same_inputs: boolean; same_tool_version: boolean;
  metric_deltas_right_minus_left: Record<string, number>; note: string };
const failure = (error: unknown) => error instanceof Error ? error.message : "The request could not be completed.";
const titleFor = (text: string) => text.replaceAll("_", " ");
const show = (value: number | null | undefined) => value == null ? "Not defined" : new Intl.NumberFormat("en", { maximumSignificantDigits: 7, notation: Math.abs(value) >= 1e6 || (value !== 0 && Math.abs(value) < 0.001) ? "scientific" : "standard" }).format(value);
const runPath = (projectId: string) => `/api/projects/${encodeURIComponent(projectId)}/runs`;
const samples: Record<ToolId, { objective: string; hypothesis: string; protocol: string; inputs: Record<string, string | number> }> = {
  formula_sweep: {
    objective: "Which supply voltages keep the current within the 80 mA limit?",
    hypothesis: "A 100 Ω resistor stays within the limit at 5 V and exceeds it at 10 V.",
    protocol: "Calculate the current at each voltage and compare it with 0.08 A.",
    inputs: { spec_json: JSON.stringify({
      parameters: { voltage_V: [5, 10], resistance_ohm: [100] },
      formulas: { current_A: "voltage_V / resistance_ohm" },
      checks: [{ name: "80 mA limit", left: "current_A", op: "le", right: "0.08" }],
    }, null, 2) },
  },
  brayton_sweep: {
    objective: "How does pressure ratio change ideal Brayton cycle efficiency?",
    hypothesis: "Ideal thermal efficiency rises with pressure ratio when gamma stays constant.",
    protocol: "Sweep pressure ratio between the selected limits. Check efficiency bounds and record the ideal-cycle assumptions.",
    inputs: { pressure_ratio_min: 2, pressure_ratio_max: 20, gamma: 1.4, points: 20 },
  },
  csv_summary: {
    objective: "Estimate the centre and spread of the measured values.",
    hypothesis: "The supplied observations have a stable mean; this needs representative, independent measurements.",
    protocol: "Review missing observations, compute descriptive statistics, and inspect the mean interval where sample size permits.",
    inputs: { column: "value", csv_text: "value\n12\n14\n13\n15\n11\n16\n14\n12" },
  },
  linear_regression: {
    objective: "Measure the linear association between x and y.",
    hypothesis: "The response increases approximately linearly with the predictor.",
    protocol: "Fit a line with an intercept. Inspect the observed values, fitted values, and residual error. Do not infer causation.",
    inputs: { x_column: "x", y_column: "y", csv_text: "x,y\n1,3.1\n2,4.8\n3,7.2\n4,8.9\n5,11.1" },
  },
  decay_ode: {
    objective: "Check a numerical decay simulation against its exact solution.",
    hypothesis: "The RK4 trajectory agrees with the analytic exponential within the stated tolerance.",
    protocol: "Solve dy/dt = −k y, calculate the analytic solution at every step, and compare the maximum absolute error.",
    inputs: { initial_value: 1, decay_rate: 0.5, duration: 10, steps: 100 },
  },
};

function ResultChart({ run }: { run: Run }) {
  const series = run.result?.series;
  if (!series?.length) return null;
  const [xKey, yKey, secondKey] = run.tool_id === "brayton_sweep"
    ? ["pressure_ratio", "efficiency", ""] : run.tool_id === "decay_ode"
      ? ["time", "value", "reference"] : ["x", "y", "fitted"];
  const xs = series.map((row) => row[xKey]);
  const ys = series.flatMap((row) => secondKey ? [row[yKey], row[secondKey]] : [row[yKey]]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
  const x = (value: number) => 60 + 570 * (value - xMin) / (xMax - xMin || 1);
  const y = (value: number) => 235 - 205 * (value - yMin) / (yMax - yMin || 1);
  const ordered = [...series].sort((a, b) => a[xKey] - b[xKey]);
  const points = (key: string) => ordered.map((row) => `${x(row[xKey])},${y(row[key])}`).join(" ");
  return <figure className={styles.chart}>
    <svg viewBox="0 0 670 285" role="img" aria-label={`${titleFor(yKey)} against ${titleFor(xKey)}. Exact values are available in the result table.`}>
      <path d="M60 20 V235 H640" fill="none" stroke="#526176" />
      {[0, 0.5, 1].map((fraction) => <g key={fraction}>
        <path d={`M60 ${235 - fraction * 205} H640`} fill="none" stroke="#293749" strokeDasharray="4 4" />
        <text x="52" y={239 - fraction * 205} textAnchor="end">{show(yMin + fraction * (yMax - yMin))}</text>
      </g>)}
      {run.tool_id !== "linear_regression" && <polyline points={points(yKey)} fill="none" stroke="#a5e7ce" strokeWidth="2.5" />}
      {secondKey && <polyline points={points(secondKey)} fill="none" stroke="#a9baff" strokeWidth="2" strokeDasharray="5 4" />}
      {run.tool_id === "linear_regression" && series.map((row, i) => <circle key={i} cx={x(row[xKey])} cy={y(row[yKey])} r="3.5" fill="#a5e7ce" />)}
      <text x="60" y="256">{show(xMin)}</text><text x="630" y="256" textAnchor="end">{show(xMax)}</text>
      <text x="345" y="277" textAnchor="middle">{titleFor(xKey)}</text>
      <text x="64" y="15">{titleFor(yKey)}</text>
    </svg>
    <figcaption>{secondKey ? `Mint: ${titleFor(yKey)}. Dashed lavender: ${titleFor(secondKey)}.` : "Ideal thermal efficiency is shown as a fraction."}
      {run.result?.series_truncated && " The plot shows the first 200 observations; all observations are included in the fit."}
    </figcaption>
  </figure>;
}

function RunDetail({ run, runs, busy, onAction, onUseInputs }: {
  run: Run; runs: Run[]; busy: boolean; onAction: (action: "approve" | "execute" | "replay") => void; onUseInputs: () => void;
}) {
  const [reviewed, setReviewed] = useState(false);
  const [comparisonId, setComparisonId] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [error, setError] = useState("");
  const path = `${runPath(run.project_id)}/${encodeURIComponent(run.id)}`;
  async function compare() {
    setError(""); setComparison(null);
    try { setComparison(await api<Comparison>(`${runPath(run.project_id)}/compare?left=${run.id}&right=${encodeURIComponent(comparisonId)}`)); }
    catch (issue) { setError(failure(issue)); }
  }
  return <section className={styles.detail} aria-labelledby="run-detail-title">
    <div className={styles.detailHeader}><span className={styles.eyebrow}>Research record · {run.id.slice(0, 8)}</span>
      <span className={`${styles.badge} ${run.status === "failed" ? styles.failed : ""}`}>{titleFor(run.status)}</span></div>
    <h2 id="run-detail-title">{run.objective}</h2>
    <p className={styles.meta}>{titleFor(run.tool_id)} · v{run.tool_version} · Evidence: {run.evidence_level}</p>
    <ol className={styles.steps}>{run.steps.map((step, index) => <li key={step.id} data-state={step.status}>
      <span>{step.status === "completed" ? "✓" : index + 1}</span><div>{step.label}<small>{step.status}</small></div>
    </li>)}</ol>
    <details open={run.status === "pending_review"} className={styles.disclosure}>
      <summary>Review the frozen experiment</summary>
      <dl><dt>Hypothesis</dt><dd>{run.hypothesis || "Not supplied."}</dd><dt>Protocol</dt><dd>{run.protocol || "Use the reviewed registered tool."}</dd></dl>
      {Object.keys(run.variables).length > 0 && <dl>{Object.entries(run.variables).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>}
      {run.assumptions.length > 0 && <ul>{run.assumptions.map((item, i) => <li key={i}>{item}</li>)}</ul>}
      {run.source.filename && <p>Dataset snapshot: {run.source.filename}</p>}
      <pre className={styles.code}>{JSON.stringify(run.inputs, null, 2)}</pre>
      <p className={styles.hash}>Input snapshot SHA-256<br /><code>{run.input_hash}</code></p>
      <p className={styles.meta}>The inputs and tool version are fixed. Use “Revise inputs” to prepare a separate experiment.</p>
    </details>
    {run.status === "pending_review" && <div className={styles.review}>
      <label><input type="checkbox" checked={reviewed} onChange={(e) => setReviewed(e.target.checked)} />
        I reviewed the inputs, assumptions and selected computational tool.</label>
      <button className={styles.primary} disabled={!reviewed || busy} onClick={() => onAction("approve")}>Approve this experiment</button>
    </div>}
    {run.status === "approved" && <div className={styles.review}><p>The reviewed input snapshot is approved. The next step runs a bounded calculation.</p>
      <button className={styles.primary} disabled={busy} onClick={() => onAction("execute")}>{busy ? "Calculating…" : "Run calculation"}</button></div>}
    {run.status === "running" && <p className={styles.notice}>This run has been claimed. Reload its record to see completion. If a worker stopped, create a new attempt with Replay.</p>}
    {run.status === "failed" && <p role="alert" className={styles.notice}>The run failed ({run.error_code}). No successful verification is claimed. Review the inputs or replay to create a new attempt.</p>}
    {run.result && <div className={styles.results}>
      <div className={styles.resultHeading}><h3>Measured computation outputs</h3><span>{run.result.verification.passed ? "✓ Numerical checks passed" : "Checks failed"}</span></div>
      <div className={styles.metrics}>{Object.entries(run.result.metrics).map(([key, value]) => <div key={key}><span>{titleFor(key)}</span><strong>{show(value)}</strong></div>)}</div>
      {run.result.mean_interval_95 && <p className={styles.notice}>95% normal-approximation mean interval: {show(run.result.mean_interval_95[0])} to {show(run.result.mean_interval_95[1])}. Review the independence and sample-size assumptions below.</p>}
      <ResultChart run={run} />
      {run.result.cases && <details className={styles.disclosure}>
        <summary>Parameters, outputs and checks for all {run.result.cases.length} cases</summary>
        {run.result.cases.map((row, index) => <div key={index}>
          <h4>Case {index + 1}</h4><pre className={styles.code}>{JSON.stringify(row, null, 2)}</pre>
        </div>)}
      </details>}
      <p>{run.result.method}</p>
      {run.result.references && run.result.references.length > 0 && <p className={styles.meta}>Method references: {run.result.references.map((reference, index) => <span key={reference.url}>{index > 0 && " · "}<a href={reference.url} target="_blank" rel="noopener noreferrer">{reference.title} ↗</a></span>)}</p>}
      <ul className={styles.limitations}>{run.result.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
      <details className={styles.disclosure}><summary>Verification and exact output values</summary>
        <ul>{run.result.verification.checks.map((item) => <li key={item}>{item}</li>)}</ul>
        {run.result.series && <div className={styles.tableScroll}><table><thead><tr>{Object.keys(run.result.series[0]).map((key) => <th key={key}>{titleFor(key)}</th>)}</tr></thead>
          <tbody>{run.result.series.map((row, index) => <tr key={index}>{Object.entries(row).map(([key, value]) => <td key={key}>{show(value)}</td>)}</tr>)}</tbody></table></div>}
      </details>
    </div>}
    <div className={styles.actions}>
      <button className={styles.secondary} disabled={busy} onClick={onUseInputs}>Revise inputs</button>
      <button className={styles.secondary} disabled={busy} onClick={() => onAction("replay")}>Replay as a new run</button>
      <a href={`${apiBase}${path}/report`}>Download report ↗</a><a href={`${apiBase}${path}/report?format=json`}>JSON record ↗</a>
    </div>
    {run.status === "completed" && <div className={styles.compare}>
      <label htmlFor="compare-run">Compare with another completed run of this tool</label>
      <div className={styles.inline}><select id="compare-run" value={comparisonId} onChange={(e) => { setComparisonId(e.target.value); setComparison(null); }}>
        <option value="">Choose a run</option>{runs.filter((item) => item.id !== run.id && item.status === "completed" && item.tool_id === run.tool_id).map((item) => <option key={item.id} value={item.id}>{item.id.slice(0, 8)} · {item.objective}</option>)}
      </select><button className={styles.secondary} disabled={!comparisonId} onClick={compare}>Compare</button></div>
      {error && <p role="alert">{error}</p>}
      {comparison && <div aria-live="polite"><p>{comparison.identical_results ? "The output hashes match." : "The output hashes differ."} {comparison.same_inputs ? "The input snapshots match." : "The input snapshots differ."}</p>
        <div className={styles.metrics}>{Object.entries(comparison.metric_deltas_right_minus_left).map(([key, value]) => <div key={key}><span>Δ {titleFor(key)}</span><strong>{show(value)}</strong></div>)}</div><p className={styles.meta}>{comparison.note}</p></div>}
    </div>}
    <details className={styles.disclosure}><summary>Provenance and activity</summary>
      <p className={styles.hash}>Tool SHA-256<br /><code>{run.tool_source_hash}</code></p>
      {run.result_hash && <p className={styles.hash}>Result SHA-256<br /><code>{run.result_hash}</code></p>}
      <p>Elapsed computation: {show(run.elapsed_ms)} ms · {Object.entries(run.environment).map(([key, value]) => `${key}: ${value}`).join(" · ")}</p>
      <ul>{run.events.map((event, i) => <li key={i}>{event.action} · {new Date(event.at).toLocaleString()}</li>)}</ul>
      {run.parent_run_id && <p>Replay of record {run.parent_run_id}</p>}
    </details>
  </section>;
}

function ProjectLab({ projectId, tools }: { projectId: string; tools: Tool[] }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [documents, setDocuments] = useState<DocumentFile[]>([]);
  const [selected, setSelected] = useState<Run | null>(null);
  const [toolId, setToolId] = useState<ToolId>("brayton_sweep");
  const [objective, setObjective] = useState(samples.brayton_sweep.objective);
  const [hypothesis, setHypothesis] = useState(samples.brayton_sweep.hypothesis);
  const [protocol, setProtocol] = useState(samples.brayton_sweep.protocol);
  const [assumptions, setAssumptions] = useState("Ideal gas with constant gamma.\nCompression and expansion are isentropic.\nNo pressure losses or temperature constraints are modelled.");
  const [variables, setVariables] = useState({ independent: "pressure ratio", dependent: "ideal thermal efficiency", controlled: "gamma" });
  const [inputs, setInputs] = useState<Record<string, string | number>>(samples.brayton_sweep.inputs);
  const [documentId, setDocumentId] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const selectedTool = tools.find((tool) => tool.id === toolId);
  const isCsv = toolId === "csv_summary" || toolId === "linear_regression";

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api<Run[]>(runPath(projectId), { signal: controller.signal }), api<DocumentFile[]>(`/api/projects/${projectId}/documents`, { signal: controller.signal })])
      .then(([records, files]) => { setRuns(records); setSelected(records[0] || null); setDocuments(files.filter((file) => file.extension === ".csv")); })
      .catch((issue) => { if (!controller.signal.aborted) setError(failure(issue)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [projectId]);

  function pickTool(id: ToolId) {
    setToolId(id); setInputs({ ...samples[id].inputs }); setObjective(samples[id].objective);
    setHypothesis(samples[id].hypothesis); setProtocol(samples[id].protocol); setDocumentId("");
    if (id === "formula_sweep") {
      setAssumptions("The resistor has constant resistance.\nVoltages are ideal steady-state inputs.");
      setVariables({ independent: "supply voltage (V)", dependent: "current (A)", controlled: "resistance (Ω)" });
      return;
    }
    setAssumptions(id === "brayton_sweep" ? "Ideal gas with constant gamma.\nIsentropic compression and expansion.\nNo pressure losses or temperature constraints." : id === "decay_ode" ? "Decay rate and duration use compatible units.\nThe decay model is a mathematical assumption." : "Observations are independent.\nThe supplied dataset is representative of the question.");
    setVariables(id === "brayton_sweep" ? { independent: "pressure ratio", dependent: "ideal thermal efficiency", controlled: "gamma" } : id === "decay_ode" ? { independent: "time", dependent: "state value", controlled: "decay rate and initial state" } : { independent: "", dependent: "", controlled: "" });
  }

  function record(run: Run) { setSelected(run); setRuns((previous) => [run, ...previous.filter((item) => item.id !== run.id)]); }
  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const payload = { ...inputs };
      if (documentId && isCsv) delete payload.csv_text;
      const created = await api<Run>(runPath(projectId), { method: "POST", body: JSON.stringify({
        objective, hypothesis, protocol, tool_id: toolId, inputs: payload,
        document_id: documentId || null,
        variables: Object.fromEntries(Object.entries(variables).filter(([, value]) => value.trim())),
        assumptions: assumptions.split("\n").map((line) => line.trim()).filter(Boolean),
      }) });
      record(created);
    } catch (issue) { setError(failure(issue)); } finally { setBusy(false); }
  }
  async function action(actionName: "approve" | "execute" | "replay") {
    if (!selected) return;
    setBusy(true); setError("");
    try { record(await api<Run>(`${runPath(projectId)}/${selected.id}/${actionName}`, { method: "POST",
      ...(actionName === "approve" ? { body: JSON.stringify({ input_hash: selected.input_hash }) } : {}) })); }
    catch (issue) { setError(failure(issue)); } finally { setBusy(false); }
  }
  function revise() {
    if (!selected) return;
    setToolId(selected.tool_id); setObjective(selected.objective); setHypothesis(selected.hypothesis); setProtocol(selected.protocol);
    setInputs({ ...selected.inputs }); setDocumentId(""); setAssumptions(selected.assumptions.join("\n"));
    setVariables({ independent: selected.variables.independent || "", dependent: selected.variables.dependent || "", controlled: selected.variables.controlled || "" });
    document.getElementById("experiment-objective")?.focus();
  }
  async function loadCsv(file: File | undefined) {
    if (!file) return;
    if (file.size > 150000) { setError("CSV text is limited to 150,000 bytes when importing from this form."); return; }
    try { const text = await file.text(); setInputs((old) => ({ ...old, csv_text: text })); setDocumentId(""); setError(""); }
    catch { setError("The selected CSV could not be read."); }
  }
  const numeric = (key: string, label: string, min: number, max: number, step: string | number = "any") => <label key={key}>{label}<input required type="number" min={min} max={max} step={step} value={inputs[key] ?? ""} onChange={(e) => setInputs({ ...inputs, [key]: e.target.value === "" ? "" : Number(e.target.value) })} /></label>;

  return <>
    {error && <p role="alert" className={styles.error}>{error}</p>}
    <div className={styles.layout}>
      <aside className={styles.planner}>
        <div className={styles.sectionLabel}><span>01 / Define</span><h2>Plan an experiment</h2></div>
        <form onSubmit={submit}>
          <label>Calculation<select value={toolId} onChange={(e) => pickTool(e.target.value as ToolId)} disabled={busy}>{tools.map((tool) => <option key={tool.id} value={tool.id}>{tool.name}</option>)}</select></label>
          <p className={styles.meta}>{selectedTool?.description}</p>
          <label htmlFor="experiment-objective">Research question<textarea id="experiment-objective" required minLength={5} maxLength={2000} rows={3} value={objective} onChange={(e) => setObjective(e.target.value)} /></label>
          <label>Testable hypothesis<textarea maxLength={2000} rows={2} value={hypothesis} onChange={(e) => setHypothesis(e.target.value)} /></label>
          <details className={styles.disclosure}><summary>Protocol, variables and assumptions</summary>
            <label>Procedure<textarea maxLength={4000} rows={3} value={protocol} onChange={(e) => setProtocol(e.target.value)} /></label>
            {Object.entries(variables).map(([key, value]) => <label key={key}>{titleFor(key)} variable<input maxLength={500} value={value} onChange={(e) => setVariables({ ...variables, [key]: e.target.value })} /></label>)}
            <label>Assumptions, one per line<textarea rows={4} maxLength={10000} value={assumptions} onChange={(e) => setAssumptions(e.target.value)} /></label>
          </details>
          <fieldset className={styles.inputs}><legend>Computational inputs</legend>
            {toolId === "formula_sweep" && <label>Numerical experiment (JSON)
              <textarea className={styles.csv} required rows={12} maxLength={16384} spellCheck={false}
                value={inputs.spec_json || ""} onChange={(e) => setInputs({ spec_json: e.target.value })} />
              <span className={styles.meta}>Edit the parameter values, equations and pass criteria. Up to 64 combinations can be tested in one run.</span>
            </label>}
            {toolId === "brayton_sweep" && <div className={styles.numericGrid}>{numeric("pressure_ratio_min", "Minimum pressure ratio", 1, 100)}{numeric("pressure_ratio_max", "Maximum pressure ratio", 1, 100)}{numeric("gamma", "Heat-capacity ratio γ", 1.001, 2)}{numeric("points", "Sweep points", 2, 200, 1)}</div>}
            {toolId === "decay_ode" && <><div className={styles.numericGrid}>{numeric("initial_value", "Initial value", 0.000001, 1e9)}{numeric("decay_rate", "Decay rate k", 0.000001, 100)}{numeric("duration", "Duration", 0.000001, 10000)}{numeric("steps", "Integration steps", 4, 2000, 1)}</div><p className={styles.meta}>Use reciprocal units for time and k. Choose enough steps that k × duration / steps ≤ 0.5.</p></>}
            {isCsv && <>
              {documents.length > 0 && <label>Dataset<select value={documentId} onChange={(e) => setDocumentId(e.target.value)}><option value="">Paste or import CSV text</option>{documents.map((file) => <option key={file.id} value={file.id}>{file.filename}</option>)}</select></label>}
              {!documentId && <><label>CSV with column headers<textarea className={styles.csv} required rows={7} maxLength={150000} value={inputs.csv_text || ""} onChange={(e) => setInputs({ ...inputs, csv_text: e.target.value })} /></label><label className={styles.fileLabel}>Import a local CSV<input type="file" accept=".csv,text/csv" onChange={(e) => loadCsv(e.target.files?.[0])} /></label></>}
              {toolId === "csv_summary" ? <label>Numeric column<input required maxLength={80} value={inputs.column || ""} onChange={(e) => setInputs({ ...inputs, column: e.target.value })} /></label> : <div className={styles.numericGrid}>{["x_column", "y_column"].map((key) => <label key={key}>{key === "x_column" ? "Predictor column (x)" : "Response column (y)"}<input required maxLength={80} value={inputs[key] || ""} onChange={(e) => setInputs({ ...inputs, [key]: e.target.value })} /></label>)}</div>}
              <p className={styles.meta}>Up to 10,000 rows and 32 columns. Blank numeric observations are counted and excluded. The run keeps its own input snapshot.</p>
            </>}
          </fieldset>
          <ul className={styles.limitations}>{selectedTool?.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
          <button className={styles.primary} disabled={busy}>{busy ? "Saving…" : "Create reviewable experiment →"}</button>
          <p className={styles.meta}>Nothing runs until you review and approve the saved inputs.</p>
        </form>
      </aside>
      <div className={styles.recordArea}>
        <div className={styles.sectionLabel}><span>02 / Review, compute, verify</span><h2>Experiment notebook</h2></div>
        {loading ? <p>Loading your research records…</p> : selected ? <RunDetail key={selected.id} run={selected} runs={runs} busy={busy} onAction={action} onUseInputs={revise} /> : <div className={styles.empty}><div>∫</div><h3>A calculation you can inspect and repeat.</h3><p>Create an experiment to review its inputs, run a bounded tool, inspect numerical checks and export the complete record.</p><span>No model or GPU required for these tools.</span></div>}
        {runs.length > 0 && <section className={styles.history} aria-labelledby="history-title"><h3 id="history-title">Project history <span>{runs.length} runs</span></h3>
          {runs.map((run) => <button key={run.id} className={selected?.id === run.id ? styles.activeRecord : ""} onClick={() => setSelected(run)} disabled={busy}>
            <span><strong>{run.objective}</strong><small>{titleFor(run.tool_id)} · {new Date(run.created_at).toLocaleString()} · {run.id.slice(0, 8)}</small></span><span className={styles.badge}>{titleFor(run.status)}</span>
          </button>)}
        </section>}
      </div>
    </div>
  </>;
}

export default function ComputationalLab() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [tools, setTools] = useState<Tool[]>([]);
  const [status, setStatus] = useState<"loading" | "ready" | "signed-out" | "error">("loading");
  const [error, setError] = useState("");
  const [name, setName] = useState("My computational research");
  const [creating, setCreating] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api<Project[]>("/api/projects", { signal: controller.signal }), api<{ tools: Tool[] }>("/api/tools", { signal: controller.signal })])
      .then(([items, catalog]) => { setProjects(items); setProjectId(items[0]?.id || ""); setTools(catalog.tools); setStatus("ready"); })
      .catch((issue) => { if (!controller.signal.aborted) { setError(failure(issue)); setStatus(issue instanceof ApiError && issue.status === 401 ? "signed-out" : "error"); } });
    return () => controller.abort();
  }, []);
  async function createProject(event: FormEvent) {
    event.preventDefault(); setCreating(true); setError("");
    try { const item = await api<Project>("/api/projects", { method: "POST", body: JSON.stringify({ name }) }); setProjects([item, ...projects]); setProjectId(item.id); }
    catch (issue) { setError(failure(issue)); } finally { setCreating(false); }
  }
  return <main className={styles.shell}>
    <header className={styles.nav}><Link href="/">← Medha workspace</Link><nav><Link href="/papers">Research Lab</Link><span>COMPUTATIONAL LAB</span></nav></header>
    <section className={styles.intro}><p className={styles.eyebrow}>Medha / Research you can reproduce</p><h1>From question<br />to calculation.</h1><p>Plan a bounded experiment, inspect every input, and keep the result with its evidence, limitations and computational history.</p>
      <div className={styles.capabilities}>{tools.length > 0 && <span>{tools.length} registered tools</span>}<span>Explicit human approval</span><span>Versioned input snapshots</span></div>
    </section>
    <div className={styles.boundary}>These tools perform reviewed deterministic calculations. They do not execute arbitrary code, run physical experiments, or certify engineering designs.</div>
    {status === "loading" && <p role="status">Opening your notebook…</p>}
    {status === "signed-out" && <section className={styles.empty}><h2>Sign in to keep your research private.</h2><p>Use your Medha workspace account to create projects and save reproducible experiments.</p><Link href="/">Open workspace to sign in →</Link></section>}
    {status === "error" && <p role="alert" className={styles.error}>{error}</p>}
    {status === "ready" && <>
      <div className={styles.projectBar}>{projects.length ? <label>Research project<select value={projectId} onChange={(e) => setProjectId(e.target.value)}>{projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></label> : <form onSubmit={createProject}><label>Create your first project<input maxLength={120} required value={name} onChange={(e) => setName(e.target.value)} /></label><button className={styles.primary} disabled={creating}>Create project</button></form>}
        <p>Private to your account. Source files and experiment records are scoped to this project.</p></div>
      {error && <p role="alert" className={styles.error}>{error}</p>}
      {projectId && <ProjectLab key={projectId} projectId={projectId} tools={tools} />}
    </>}
    <footer className={styles.footer}>A computational result is evidence about a model under its assumptions. It is not proof that the model describes the real world.</footer>
  </main>;
}
