"use client";

import Link from "next/link";
import { type FormEvent, useCallback, useEffect, useState } from "react";
import { RunConsole } from "@/components/agent-run-console";
import { api, apiBase, ApiError, type DocumentFile, type ModelCatalog, type Project } from "@/lib/api";
import { isTerminalRun, type AgentRun } from "@/lib/agent";
import {
  availableProfiles, buildReproductionPayload, canPublishReproduction, documentDetailPath,
  isCsvDocument, isPaperDocument, plotData, reproductionDownload, reproductionOutputTokens, reproductionPath, validateSourceUpload,
  type DocumentDetail, type Reproduction, type ReproductionConfig, type ReproductionDraft, type ReproductionProfile,
} from "@/lib/reproduction";
import styles from "./reproduce.module.css";

const failure = (issue: unknown) => issue instanceof Error ? issue.message : "This request could not be completed.";
const title = (value: string) => value.replaceAll("_", " ");
const show = (value: number | null | undefined) => value == null || !Number.isFinite(value) ? "Not defined" :
  new Intl.NumberFormat("en", { maximumSignificantDigits: 8, notation: Math.abs(value) >= 1e6 || (value !== 0 && Math.abs(value) < .001) ? "scientific" : "standard" }).format(value);
const sourcePath = (projectId: string) => `/api/projects/${encodeURIComponent(projectId)}/documents`;
const readerLink = (projectId: string, documentId: string, page = 1) =>
  `/papers/reader?project=${encodeURIComponent(projectId)}&document=${encodeURIComponent(documentId)}&page=${page}`;

function SourcePicker({ kind, projectId, documents, selected, csvBytes, disabled, onSelect, onUpload }: {
  kind: "paper" | "dataset"; projectId: string; documents: DocumentFile[]; selected: string; csvBytes: number;
  disabled: boolean; onSelect: (id: string) => void; onUpload: (document: DocumentFile) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [uploadKey, setUploadKey] = useState(0);
  const eligible = documents.filter(kind === "paper" ? isPaperDocument : isCsvDocument);
  async function upload() {
    if (!file || uploading) return;
    setUploading(true); setError("");
    try {
      validateSourceUpload(file, kind, csvBytes);
      const data = new FormData(); data.set("file", file); data.set("use_semantic", "false");
      const document = await api<DocumentFile>(sourcePath(projectId), { method: "POST", body: data });
      onUpload(document); onSelect(document.id); setFile(null); setUploadKey((value) => value + 1);
    } catch (issue) { setError(failure(issue)); }
    finally { setUploading(false); }
  }
  return <fieldset className={styles.source} disabled={disabled || uploading}>
    <legend>{kind === "paper" ? "Paper or research note" : "Dataset"}</legend>
    <label>Choose a saved {kind}
      <select value={selected} onChange={(event) => onSelect(event.target.value)}>
        <option value="">Select a project source</option>
        {eligible.map((document) => <option key={document.id} value={document.id}>{document.filename}</option>)}
      </select>
    </label>
    <details><summary>Upload a {kind === "paper" ? "paper" : "CSV dataset"}</summary>
      <label>Source file<input key={uploadKey} type="file" accept={kind === "paper" ? ".pdf,.txt,.md" : ".csv"} onChange={(event) => { setFile(event.target.files?.[0] ?? null); setError(""); }} /></label>
      <button type="button" className={styles.secondary} disabled={!file} onClick={() => void upload()}>{uploading ? "Saving source…" : "Upload to project"}</button>
      <p className={styles.hint}>{kind === "paper" ? "Use a digital PDF or text file. Scanned PDFs need OCR before upload." : `UTF-8 CSV, up to ${csvBytes.toLocaleString()} bytes. Include a header row and numeric observations.`} Uploads stay in this project. Semantic indexing is off.</p>
    </details>
    {uploading && <p role="status" className={styles.hint}>Preserving the original and indexing its text…</p>}
    {error && <p role="alert" className={styles.error}>{error}</p>}
  </fieldset>;
}

function Planner({ projectId, documents, config, profiles, onUpload, onCreated }: {
  projectId: string; documents: DocumentFile[]; config: ReproductionConfig; profiles: ReproductionProfile[];
  onUpload: (document: DocumentFile) => void; onCreated: (value: Reproduction) => void;
}) {
  const [draft, setDraft] = useState<ReproductionDraft>({
    projectId, paperId: "", datasetId: "", passageId: "", quote: "",
    goal: "Recompute the reported result from this paper and dataset, compare it with the stated target, and produce a tested analysis app and evidence report.",
    method: config.methods[0]?.id ?? "csv_summary", column: "", xColumn: "", yColumn: "", columnUnit: "", xUnit: "", yUnit: "",
    metric: "", target: "", tolerance: "", profileId: "", maxTokens: "120000", maxCost: "1", maxSeconds: "3600",
  });
  const [paper, setPaper] = useState<DocumentDetail | null>(null);
  const [dataset, setDataset] = useState<DocumentDetail | null>(null);
  const [paperError, setPaperError] = useState("");
  const [datasetError, setDatasetError] = useState("");
  const [moreBusy, setMoreBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const selectedPassage = paper?.passages.find((item) => item.id === draft.passageId);
  const method = config.methods.find((item) => item.id === draft.method);
  const profileOptions = availableProfiles(profiles);
  const update = (key: keyof ReproductionDraft, value: string) => setDraft((current) => ({ ...current, [key]: value }));

  useEffect(() => {
    const controller = new AbortController();
    if (draft.paperId) api<DocumentDetail>(documentDetailPath(projectId, draft.paperId), { signal: controller.signal })
      .then((detail) => { if (!controller.signal.aborted) setPaper(detail); })
      .catch((issue) => { if (!controller.signal.aborted) setPaperError(failure(issue)); });
    return () => controller.abort();
  }, [projectId, draft.paperId]);
  useEffect(() => {
    const controller = new AbortController();
    if (draft.datasetId) api<DocumentDetail>(documentDetailPath(projectId, draft.datasetId), { signal: controller.signal })
      .then((detail) => { if (!controller.signal.aborted) setDataset(detail); })
      .catch((issue) => { if (!controller.signal.aborted) setDatasetError(failure(issue)); });
    return () => controller.abort();
  }, [projectId, draft.datasetId]);

  async function morePassages() {
    if (!paper || moreBusy) return;
    const documentId = paper.document.id;
    setMoreBusy(true); setPaperError("");
    try {
      const next = await api<DocumentDetail>(documentDetailPath(projectId, documentId, paper.passages.length));
      setPaper((current) => current?.document.id === documentId ? { ...current,
        passages: [...current.passages, ...next.passages.filter((item) => !current.passages.some((old) => old.id === item.id))],
        has_more: next.has_more && next.passages.length > 0,
      } : current);
    } catch (issue) { setPaperError(failure(issue)); }
    finally { setMoreBusy(false); }
  }
  async function create(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const body = buildReproductionPayload(draft, { config, profiles, paper, dataset,
        datasetFile: documents.find((document) => document.id === draft.datasetId) });
      onCreated(await api<Reproduction>("/api/reproductions", { method: "POST", body: JSON.stringify(body) }));
    } catch (issue) { setError(failure(issue)); }
    finally { setBusy(false); }
  }
  const columns = dataset?.columns ?? [];
  const columnSelect = (label: string, key: "column" | "xColumn" | "yColumn") => <label>{label}
    <select required value={draft[key]} onChange={(event) => update(key, event.target.value)} disabled={!columns.length}>
      <option value="">Choose a CSV column</option>{columns.map((column) => <option key={column} value={column}>{column}</option>)}
    </select>
  </label>;
  return <section className={styles.planner} aria-labelledby="new-reproduction">
    <div className={styles.sectionHead}><div><p className={styles.eyebrow}>01 / Define the comparison</p><h2 id="new-reproduction">Paper + data, with a clear target.</h2></div></div>
    <form onSubmit={create}>
      <fieldset className={styles.formFields} disabled={busy}>
        <div className={styles.sourceGrid}>
          <SourcePicker kind="paper" projectId={projectId} documents={documents} selected={draft.paperId} csvBytes={config.limits.csv_bytes} disabled={busy}
            onUpload={onUpload} onSelect={(id) => { setPaper(null); setPaperError(""); setDraft((current) => ({ ...current, paperId: id, passageId: "", quote: "" })); }} />
          <SourcePicker kind="dataset" projectId={projectId} documents={documents} selected={draft.datasetId} csvBytes={config.limits.csv_bytes} disabled={busy}
            onUpload={onUpload} onSelect={(id) => { setDataset(null); setDatasetError(""); setDraft((current) => ({ ...current, datasetId: id, column: "", xColumn: "", yColumn: "" })); }} />
        </div>
        {paperError && <p role="alert" className={styles.error}>{paperError}</p>}
        {datasetError && <p role="alert" className={styles.error}>{datasetError}</p>}
        {draft.paperId && !paper && !paperError && <p role="status" className={styles.hint}>Loading the paper’s stored passages…</p>}
        {paper && <section className={styles.passage} aria-labelledby="source-passage">
          <div className={styles.sectionHead}><h3 id="source-passage">Choose the reported finding</h3><Link href={readerLink(projectId, paper.document.id, selectedPassage?.page || 1)}>Open paper ↗</Link></div>
          <label>Stored passage<select required value={draft.passageId} onChange={(event) => setDraft((current) => ({ ...current, passageId: event.target.value, quote: "" }))}>
            <option value="">Select a passage to quote</option>{paper.passages.map((passage, index) => <option key={passage.id} value={passage.id}>{passage.page ? `Page ${passage.page}` : `Passage ${index + 1}`} · {passage.content.slice(0, 100)}</option>)}
          </select></label>
          {paper.has_more && <button type="button" className={styles.secondary} disabled={moreBusy} onClick={() => void morePassages()}>{moreBusy ? "Loading passages…" : "Load more passages"}</button>}
          {!paper.passages.length && <p className={styles.notice}>No extractable passages are available. Use a digital PDF or text source.</p>}
          {selectedPassage && <><pre className={styles.excerpt}>{selectedPassage.content}</pre>
            <label>Verbatim quotation<textarea required maxLength={2000} rows={3} value={draft.quote} onChange={(event) => update("quote", event.target.value)} placeholder="Copy the relevant sentence or exact span from the passage above." /></label>
            <p className={styles.hint}>The report checks this quote against the stored passage. Enter the numeric target and tolerance below; a matching calculation does not establish scientific replication.</p>
          </>}
        </section>}
        <div className={styles.fieldGrid}>
          <label>Analysis method<select value={draft.method} onChange={(event) => setDraft((current) => ({ ...current, method: event.target.value as ReproductionDraft["method"], metric: "" }))}>
            {config.methods.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select></label>
          <label>Metric to compare<select required value={draft.metric} onChange={(event) => update("metric", event.target.value)}>
            <option value="">Choose a reported metric</option>{method?.metrics.map((metric) => <option key={metric} value={metric}>{title(metric)}</option>)}
          </select></label>
          {draft.method === "csv_summary" ? <>{columnSelect("Measurement column", "column")}
            <label>Measurement unit<input required maxLength={64} value={draft.columnUnit} onChange={(event) => update("columnUnit", event.target.value)} placeholder="e.g. V, s, or 1 for dimensionless" /></label></> : <>
            {columnSelect("Predictor column (x)", "xColumn")}{columnSelect("Response column (y)", "yColumn")}
            <label>Predictor unit<input required maxLength={64} value={draft.xUnit} onChange={(event) => update("xUnit", event.target.value)} placeholder="e.g. s" /></label>
            <label>Response unit<input required maxLength={64} value={draft.yUnit} onChange={(event) => update("yUnit", event.target.value)} placeholder="e.g. V" /></label>
          </>}
          <label>Reported target<input required type="number" step="any" min={-1e18} max={1e18} value={draft.target} onChange={(event) => update("target", event.target.value)} placeholder="Value stated in the paper" /></label>
          <label>Absolute tolerance<input required type="number" step="any" min={0} max={1e12} value={draft.tolerance} onChange={(event) => update("tolerance", event.target.value)} placeholder="Allowed difference in the metric’s unit" /></label>
        </div>
        {draft.datasetId && !dataset && !datasetError && <p role="status" className={styles.hint}>Reading dataset headers…</p>}
        {dataset && !columns.length && <p className={styles.notice}>No usable CSV columns were found. Check the dataset’s header row.</p>}
        <label>Goal<textarea required rows={3} minLength={10} maxLength={3000} value={draft.goal} onChange={(event) => update("goal", event.target.value)} /></label>
        <section className={styles.model} aria-labelledby="model-and-budget"><h3 id="model-and-budget">Model and limits</h3>
          <label>Configured model profile<select required value={draft.profileId} onChange={(event) => update("profileId", event.target.value)}>
            <option value="">Choose a model for this run</option>{profileOptions.map((profile) => <option key={profile.id} value={profile.id}>{profile.id} · {profile.model} · {profile.tier}</option>)}
          </select></label>
          {!profileOptions.length && <p className={styles.notice}>No compatible model profile is available to your account. This workflow requires tool support, configured credentials, and at least {reproductionOutputTokens.toLocaleString()} output tokens per call. An operator must configure one before you can start. <Link href="/models">Inspect model configuration →</Link></p>}
          {profileOptions.length > 0 && profiles.length > profileOptions.length && <p className={styles.hint}>Some profiles are unavailable for this workflow. A profile must be enabled, support tools, have any required credentials, and allow at least {reproductionOutputTokens.toLocaleString()} output tokens per call.</p>}
          <p className={styles.hint}>Starting a run sends its goal and selected source context to this configured provider. Planning counts toward the budget. Your account and workspace allowances may be lower.</p>
          <div className={styles.budgetGrid}>
            <label>Maximum tokens<input required type="number" min={1} max={1000000} step={1} value={draft.maxTokens} onChange={(event) => update("maxTokens", event.target.value)} /></label>
            <label>Maximum cost (USD)<input required type="number" min={0} max={1000} step="any" value={draft.maxCost} onChange={(event) => update("maxCost", event.target.value)} /></label>
            <label>Time limit (seconds)<input required type="number" min={1} max={86400} step={1} value={draft.maxSeconds} onChange={(event) => update("maxSeconds", event.target.value)} /></label>
          </div>
          <details><summary>Execution scope and required tools</summary><p className={styles.hint}>The run can take up to 160 steps, 24 calls per tool and 2 repairs. Code executes in the separate sandbox worker. Plans and higher-risk actions still require exact approval.</p><ul className={styles.toolList}>{config.required_tools.map((tool) => <li key={tool}><code>{tool}</code></li>)}</ul></details>
        </section>
      </fieldset>
      {!config.sandbox_enabled && <p className={styles.notice}>The sandbox worker is disabled. An operator must enable isolated execution before this workflow can run.</p>}
      {error && <p role="alert" className={styles.error}>{error}</p>}
      <div className={styles.formFoot}><button className={styles.primary} disabled={busy || !config.sandbox_enabled || !profileOptions.length || !paper || !dataset}>{busy ? "Creating the plan…" : "Create a plan for review →"}</button><p className={styles.hint}>Nothing executes until its required approvals are recorded.</p></div>
    </form>
  </section>;
}

function ResultPlot({ value }: { value: Reproduction }) {
  const result = value.result;
  if (!result) return null;
  const plot = plotData(value.spec.method, result.series);
  if (!plot) return <p className={styles.notice}>No valid numeric series is available for a plot. Inspect the downloaded record for details.</p>;
  const xLabel = result.axis_labels?.x ?? (value.spec.method === "linear_regression" ? `${value.spec.columns.x_column} (${value.spec.input_units.x_column})` : "Observation index");
  const yLabel = result.axis_labels?.y ?? (value.spec.method === "linear_regression" ? `${value.spec.columns.y_column} (${value.spec.input_units.y_column})` : `${value.spec.columns.column} (${value.spec.input_units.column})`);
  return <><figure className={styles.plot}>
    <svg viewBox="0 0 660 284" role="img" aria-label={`${yLabel} against ${xLabel}. Exact values appear in the table below.`}>
      <path d="M64 24 V220 H630" fill="none" stroke="currentColor" />
      <path d="M64 36 H616" fill="none" stroke="currentColor" opacity=".2" strokeDasharray="4 4" />
      {plot.fitted.length > 0 && <polyline points={plot.fitted.map((point) => `${point.x},${point.y}`).join(" ")} fill="none" stroke="#a9baff" strokeWidth="2" strokeDasharray="5 4" />}
      {plot.points.map((point, index) => <circle key={index} cx={point.x} cy={point.y} r="3.5" fill="#a5e7ce" />)}
      <text x="58" y="40" textAnchor="end">{show(plot.yMax)}</text><text x="58" y="222" textAnchor="end">{show(plot.yMin)}</text>
      <text x="64" y="242">{show(plot.xMin)}</text><text x="616" y="242" textAnchor="end">{show(plot.xMax)}</text>
      <text x="64" y="17">{yLabel}</text><text x="340" y="271" textAnchor="middle">{xLabel}</text>
    </svg>
    <figcaption>Mint: observations.{plot.fitted.length > 0 && " Dashed lavender: fitted values."}{plot.omitted > 0 && ` Showing the first ${plot.rows.length} of ${result.series.length} supplied observations.`}{result.series_truncated && " The saved plotting series is truncated; the calculation uses the full accepted dataset."}</figcaption>
  </figure><details className={styles.disclosure}><summary>Inspect the exact plotted values</summary><div className={styles.tableScroll}><table>
    <caption>Source values used in this plot</caption><thead><tr>{plot.keys.map((key) => <th key={key} scope="col">{title(key)}</th>)}</tr></thead>
    <tbody>{plot.rows.map((row, index) => <tr key={index}>{plot.keys.map((key) => <td key={key}>{String(row[key])}</td>)}</tr>)}</tbody>
  </table></div></details></>;
}

function Results({ value, busy, error, publish }: { value: Reproduction; busy: boolean; error: string; publish: () => void }) {
  const result = value.result;
  const report = reproductionDownload(value, "report");
  const bundle = reproductionDownload(value, "bundle");
  return <section className={styles.results} aria-labelledby="results-title">
    <div className={styles.sectionHead}><div><p className={styles.eyebrow}>03 / Inspect and keep the evidence</p><h2 id="results-title">Results and deliverables</h2></div>{value.studio_app_id && <span className={styles.badge}>Saved to this project</span>}</div>
    {result ? <>
      <div className={styles.comparison} data-match={result.comparison.status === "matched"}>
        <h3>{result.comparison.status === "matched" ? "Within the chosen tolerance" : "Outside the chosen tolerance"}</h3>
        <p>{title(result.comparison.metric)}: observed <strong>{show(result.comparison.observed)}</strong>, target <strong>{show(result.comparison.target)}</strong>, absolute tolerance <strong>{show(result.comparison.absolute_tolerance)}</strong>. Difference: {show(result.comparison.difference)}.</p>
        <p className={styles.hint}>This compares a computation with your stated target. It does not establish that the study or its scientific claim has been replicated.</p>
      </div>
      <dl className={styles.metrics}>{Object.entries(result.metrics).map(([metric, number]) => <div key={metric}><dt>{title(metric)}</dt><dd>{show(number)} <small>{result.units[metric] ?? ""}</small></dd></div>)}</dl>
      <ResultPlot value={value} />
      {result.assumptions.length > 0 && <><h3>Assumptions</h3><ul className={styles.notes}>{result.assumptions.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
      {result.unresolved.length > 0 && <><h3>Unresolved questions</h3><ul className={styles.notes}>{result.unresolved.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
    </> : <p className={styles.hint}>{isTerminalRun(value.run.state) ? "Publish results after the required checks pass to save the analysis app and its computed outputs. The terminal run’s evidence record remains downloadable if checks failed." : "The computation, plot, and analysis app appear here after execution and the required checks."}</p>}
    {!value.studio_app_id && <button className={styles.primary} disabled={busy || !canPublishReproduction(value)} onClick={publish}>{busy ? "Saving checked results…" : "Publish results to this project"}</button>}
    {value.publication_error && <p role="alert" className={styles.error}>{value.publication_error}</p>}
    {error && <p role="alert" className={styles.error}>{error}</p>}
    <div className={styles.downloads}>
      {value.studio_app_id && <Link className={styles.secondary} href={`/studio?app=${encodeURIComponent(value.studio_app_id)}`}>Open analysis app in Studio ↗</Link>}
      {report && <a className={styles.secondary} href={`${apiBase}${report}`}>Download evidence report ↓</a>}
      {bundle && <a className={styles.secondary} href={`${apiBase}${bundle}`}>Download reproduction bundle ↓</a>}
    </div>
    <p className={styles.hint}>Publication here saves a private project deliverable. Every report identifies the tested scope, limitations, source snapshots, and checks. Editing an app creates a new revision that must be tested again.</p>
  </section>;
}

function ProjectReproductions({ projectId, config, profiles }: { projectId: string; config: ReproductionConfig; profiles: ReproductionProfile[] }) {
  const [documents, setDocuments] = useState<DocumentFile[]>([]);
  const [records, setRecords] = useState<Reproduction[]>([]);
  const [selected, setSelected] = useState("");
  const [showPlanner, setShowPlanner] = useState(true);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [publishError, setPublishError] = useState("");
  const [publishing, setPublishing] = useState(false);
  const [revision, setRevision] = useState(0);
  const active = records.find((item) => item.run.id === selected);
  const state = active?.run.state;
  const accept = useCallback((value: Reproduction) => setRecords((current) => current.some((item) => item.run.id === value.run.id)
    ? current.map((item) => item.run.id === value.run.id ? value : item) : [value, ...current]), []);
  const updateRun = useCallback((run: AgentRun) => setRecords((current) => current.map((item) => item.run.id === run.id ? { ...item, run } : item)), []);
  const upload = useCallback((document: DocumentFile) => setDocuments((current) => [document, ...current]), []);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api<DocumentFile[]>(sourcePath(projectId), { signal: controller.signal }),
      api<{ reproductions: Reproduction[] }>(`/api/reproductions?project_id=${encodeURIComponent(projectId)}`, { signal: controller.signal })])
      .then(([files, values]) => {
        if (controller.signal.aborted) return;
        setDocuments(files); setRecords(values.reproductions); setSelected((current) => values.reproductions.some((item) => item.run.id === current) ? current : values.reproductions[0]?.run.id ?? "");
      }).catch((issue) => { if (!controller.signal.aborted) setError(failure(issue)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [projectId, revision]);

  useEffect(() => {
    if (!selected || !state || !isTerminalRun(state)) return;
    const controller = new AbortController();
    api<Reproduction>(reproductionPath(selected), { signal: controller.signal }).then((value) => {
      if (!controller.signal.aborted) accept(value);
    }).catch((issue) => { if (!controller.signal.aborted) setError(failure(issue)); });
    return () => controller.abort();
  }, [selected, state, accept]);

  async function publish() {
    if (!active || publishing || !canPublishReproduction(active)) return;
    setPublishing(true); setPublishError("");
    try { accept(await api<Reproduction>(`${reproductionPath(active.run.id)}/publish`, { method: "POST", body: "{}" })); }
    catch (issue) { setPublishError(failure(issue)); }
    finally { setPublishing(false); }
  }
  function created(value: Reproduction) { accept(value); setSelected(value.run.id); setShowPlanner(false); setPublishError(""); }
  return <>
    <div className={styles.projectActions}><button className={styles.secondary} onClick={() => setShowPlanner((value) => !value)}>{showPlanner ? "Hide new-run form" : "New reproduction +"}</button><button className={styles.textButton} disabled={loading || publishing} onClick={() => { setLoading(true); setError(""); setRevision((value) => value + 1); }}>Refresh project</button></div>
    {error && <p role="alert" className={styles.error}>{error}</p>}
    {loading && <p role="status" className={styles.hint}>Loading saved sources and reproductions…</p>}
    {showPlanner && !loading && <Planner key={projectId} projectId={projectId} documents={documents} config={config} profiles={profiles} onUpload={upload} onCreated={created} />}
    <section className={styles.history} aria-labelledby="saved-runs"><div className={styles.sectionHead}><h2 id="saved-runs">Your reproduction records</h2><span className={styles.hint}>{records.length} saved</span></div>
      {records.length ? <div className={styles.recordList}>{records.map((item) => <button key={item.run.id} aria-pressed={item.run.id === selected} disabled={publishing} onClick={() => { setSelected(item.run.id); setPublishError(""); }}><strong>{item.run.goal}</strong><span>{item.spec.paper.filename} + {item.spec.dataset.filename}</span><small>{title(item.run.state)} · {new Date(item.run.created_at).toLocaleDateString()}</small></button>)}</div> : <p className={styles.hint}>Create a plan above to begin. You can return to this project to resume its approvals and inspect saved results.</p>}
    </section>
    {active && <>
      <section className={styles.binding} aria-labelledby="frozen-sources"><div className={styles.sectionHead}><div><p className={styles.eyebrow}>02 / Review, run, and verify</p><h2 id="frozen-sources">The sources behind this run</h2></div><Link href={`/agent?run=${encodeURIComponent(active.run.id)}`}>Open Agent console ↗</Link></div>
        <div className={styles.sourceGrid}><div><h3>Paper</h3><Link href={readerLink(projectId, active.spec.paper.document_id, active.spec.paper.page || 1)}>{active.spec.paper.filename} ↗</Link><blockquote>{active.spec.paper.quote}</blockquote><p className={styles.hash}>Original SHA-256 {active.spec.paper.sha256}</p></div><div><h3>Dataset</h3><p>{active.spec.dataset.filename}</p><p>{title(active.spec.method)} · {Object.values(active.spec.columns).join(" / ")}</p><p>Target {title(active.spec.target.metric)} = {show(active.spec.target.value)} ± {show(active.spec.target.absolute_tolerance)}</p><p className={styles.hash}>Original SHA-256 {active.spec.dataset.sha256}</p></div></div>
        <p className={styles.hash}>Source and plan binding {active.spec.binding_sha256}</p>
      </section>
      <RunConsole key={`${active.run.id}:${revision}`} initialRun={active.run} onUpdate={updateRun} editableCriteria={false} />
      <Results value={active} busy={publishing} error={publishError} publish={() => void publish()} />
    </>}
  </>;
}

export default function ReproducePage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("");
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [config, setConfig] = useState<ReproductionConfig | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "signed-out" | "disabled" | "error">("loading");
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [name, setName] = useState("");
  const [creating, setCreating] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setStatus("loading"); setError("");
      try {
        const [items, models] = await Promise.all([api<Project[]>("/api/projects", { signal: controller.signal }), api<ModelCatalog>("/api/models", { signal: controller.signal })]);
        if (controller.signal.aborted) return;
        setProjects(items); setCatalog(models);
        const requested = new URLSearchParams(window.location.search).get("project");
        setProjectId((current) => items.some((item) => item.id === current) ? current : items.find((item) => item.id === requested)?.id ?? items[0]?.id ?? "");
        if (!models.gateway?.enabled) { setStatus("disabled"); return; }
        const settings = await api<ReproductionConfig>("/api/reproductions/config", { signal: controller.signal });
        if (controller.signal.aborted) return;
        setConfig(settings); setStatus("ready");
      } catch (issue) {
        if (!controller.signal.aborted) { setError(failure(issue)); setStatus(issue instanceof ApiError && issue.status === 401 ? "signed-out" : "error"); }
      }
    }
    void load(); return () => controller.abort();
  }, [revision]);
  async function createProject(event: FormEvent) {
    event.preventDefault(); setCreating(true); setError("");
    try { const project = await api<Project>("/api/projects", { method: "POST", body: JSON.stringify({ name: name.trim() }) }); setProjects((current) => [project, ...current]); setProjectId(project.id); setName(""); }
    catch (issue) { setError(failure(issue)); } finally { setCreating(false); }
  }
  return <main className={styles.shell}>
    <header className={styles.nav}><Link href="/">← Medha workspace</Link><nav aria-label="Research navigation"><Link href="/papers">Sources</Link><Link href="/lab">Lab</Link><Link href="/studio">Studio</Link></nav></header>
    <section className={styles.intro}><p className={styles.eyebrow}>Medha / Evidence into computation</p><h1>Follow a finding<br />back to the data.</h1><p>Choose a paper and dataset. Review the plan, run the analysis, and keep a plot, a tested analysis app, and a report that shows what was checked.</p><ol className={styles.flow}><li><span>01</span> Sources + target</li><li><span>02</span> Approved plan + computation</li><li><span>03</span> Checks + deliverables</li></ol></section>
    {status === "loading" && <p role="status">Checking your project and execution configuration…</p>}
    {status === "signed-out" && <section className={styles.empty}><h2>Sign in to reproduce a result.</h2><p>Sources, approvals, and computation records stay private to your account.</p><Link href="/">Open workspace to sign in →</Link></section>}
    {status === "disabled" && <section className={styles.empty}><h2>The agent harness is not enabled.</h2><p>This workflow needs a configured model, the required tool permissions, and a separate sandbox worker. An operator can enable these for your account.</p><Link href="/models">Inspect model configuration →</Link></section>}
    {status === "error" && <section className={styles.empty}><h2>This workflow is not ready yet.</h2><p role="alert" className={styles.error}>{error}</p><p>Missing model allowances, required tools, or worker configuration must be resolved by an operator. Your existing project sources remain available.</p><button className={styles.secondary} onClick={() => setRevision((value) => value + 1)}>Check again</button></section>}
    {status === "ready" && config && <>
      <section className={styles.projectBar}>{projects.length ? <label>Research project<select value={projectId} onChange={(event) => setProjectId(event.target.value)}>{projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></label> : <form onSubmit={createProject}><label>Create your first research project<input required maxLength={120} value={name} onChange={(event) => setName(event.target.value)} placeholder="Paper reproduction" /></label><button className={styles.primary} disabled={creating || !name.trim()}>{creating ? "Creating…" : "Create project"}</button></form>}<p>Source originals, their hashes, and the run’s approved criteria stay together in this project.</p></section>
      {error && <p role="alert" className={styles.error}>{error}</p>}
      {projectId && <ProjectReproductions key={projectId} projectId={projectId} config={config} profiles={catalog?.gateway?.profiles ?? []} />}
    </>}
    <footer className={styles.footer}>A checked computation is evidence under stated assumptions. Scientific interpretation remains open to review.</footer>
  </main>;
}
