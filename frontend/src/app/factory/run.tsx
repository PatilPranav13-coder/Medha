import { type FormEvent, useEffect, useRef, useState } from "react";
import { Activity, CheckCheck, Download, FileCode2, GitBranch, ListChecks, RotateCw } from "lucide-react";
import { api, apiBase, ApiError } from "@/lib/api";
import { checkMeasurements, eventCursor, reportAvailable, versionPath, webRuntimes, canDownload, displayTime, eligibility, human, platformNames, platforms, projectPath, waitingForWorker, type Platform, type Workers, type Control, type FactoryRun } from "./types";
import { Status, TeamPanel } from "./tasks";
import styles from "./factory.module.css";

const tabs = [
  { name: "Overview", icon: ListChecks }, { name: "Team and tasks", icon: GitBranch },
  { name: "Files", icon: FileCode2 }, { name: "Build centre", icon: CheckCheck }, { name: "Activity", icon: Activity },
] as const;
type Tab = typeof tabs[number]["name"];
const number = (n: number) => n.toLocaleString();

function Content({ value }: { value: unknown }) {
  if (value === null || value === undefined || value === "") return null;
  if (Array.isArray(value)) return <ul>{value.map((item, index) => <li key={index}><Content value={item} /></li>)}</ul>;
  if (typeof value === "object") {
    return <dl className={styles.structured}>{Object.entries(value).map(([label, item]) =>
      <div key={label}><dt>{human(label)}</dt><dd><Content value={item} /></dd></div>)}</dl>;
  }
  return <span className={styles.multiline}>{String(value)}</span>;
}

function Overview({ run }: { run: FactoryRun }) {
  const fields = [["Product requirements", run.plan?.prd], ["Features", run.plan?.features],
    ["Architecture", run.plan?.architecture], ["Technology stack", run.plan?.stack], ["Open questions", run.plan?.questions]] as const;
  return <div className={styles.stack}>
    <section className={styles.panel}><h2>Application brief</h2><p className={styles.multiline}>{run.description}</p>
      <dl className={styles.details}>
        <div><dt>Target platforms</dt><dd>{run.platforms.map(platform => platformNames[platform]).join(", ")}</dd></div>
        {run.web_runtime && run.web_runtime !== "auto" && <div><dt>Required runtime</dt><dd>{webRuntimes[run.web_runtime]}</dd></div>}
        <div><dt>Concurrency limit</dt><dd>{number(run.max_parallel)}</dd></div>
        {run.model && <div><dt>Selected model</dt><dd>{run.model}</dd></div>}
        <div><dt>Run ID</dt><dd><code>{run.id}</code></dd></div>
      </dl>
    </section>
    {fields.filter(([, data]) => data != null && data !== "" && !(Array.isArray(data) && !data.length)).map(([name, data]) =>
      <section key={name} className={styles.panel}><h2>{name}</h2><Content value={data} /></section>)}
    {!run.plan?.prd && <p className={styles.empty}>The main agent’s plan will appear here when it is saved.</p>}
  </div>;
}

function Files({ run, url }: { run: FactoryRun; url: string }) {
  const [chosen, setChosen] = useState("");
  const paths = Object.keys(run.files).sort();
  const path = paths.includes(chosen) ? chosen : paths[0];
  return <section className={styles.panel}>
    <div className={styles.sectionTitle}><h2>Project files</h2>{paths.length > 0 && <a className="secondary-button" href={apiBase + url + "/source"} download><Download size={15} />Download source ZIP</a>}</div>
    {path ? <div className={styles.fileGrid}>
      <div className={styles.tree} aria-label="Source files">{paths.map(file =>
        <button key={file} aria-pressed={path === file} onClick={() => setChosen(file)}><FileCode2 size={14} />{file}</button>)}</div>
      <div className={styles.viewer}><h3>{path}</h3><pre tabIndex={0} aria-label={`Source of ${path}`}><code>{run.files[path]}</code></pre></div>
    </div> : <p className={styles.empty}>Integrated source files will appear here.</p>}
  </section>;
}

function Builds({ run, url }: { run: FactoryRun; url: string }) {
  const checks = run.verification?.checks || [];
  const builds = run.verification?.builds || [];
  return <div className={styles.stack}>
    <section className={styles.panel}>
      <div className={styles.sectionTitle}>
        <h2>Platform builds</h2>
        {reportAvailable(run.verification?.source_sha256) && <a className="secondary-button" href={apiBase + url + "/report"} download>
          <Download size={14} />Download report
        </a>}
      </div>
      {run.verification?.source_sha256 && <small>Source SHA-256 <code>{run.verification.source_sha256}</code></small>}
      <div className={styles.results}>{run.platforms.map(platform => {
        const build = builds.find(item => item.platform === platform);
        return <div key={platform}>
          <div><strong>{platformNames[platform]}</strong>{build ? <Status value={build.status} /> : <span>Awaiting build</span>}</div>
          {build?.detail && <p>{build.detail}</p>}{build?.sha256 && <small>SHA-256 <code>{build.sha256}</code></small>}
          {canDownload(build) && <a className="secondary-button" href={`${apiBase}${url}/builds/${encodeURIComponent(platform)}`} download>
            <Download size={14} />Download {platformNames[platform]} build
          </a>}
        </div>;
      })}</div>
    </section>
    <section className={styles.panel}><h2>Verification results</h2>
      {!checks.length && <p className={styles.empty}>No checks have reported results yet.</p>}
      <div className={styles.results}>{checks.map((check, index) => <div key={`${check.name}-${index}`}>
        <div><strong>{check.name}</strong><Status value={check.status} /></div>
        {check.detail && <p>{check.detail}</p>}
        <small>{[check.profile, checkMeasurements(check)].filter(Boolean).join(" · ")}</small>
        {check.output_sha256 && <small>Compiled SHA-256 <code>{check.output_sha256}</code></small>}
        <details><summary>Evidence</summary><Content value={check} /></details>
      </div>)}</div>
      {run.verification?.error && <p className={styles.error}>{run.verification.error}</p>}
    </section>
    {!!run.build_history?.length && <section className={styles.panel}><h2>Build history</h2>
      {[...run.build_history].reverse().map(item => {
        const source = versionPath(item.attempt_id, "source");
        const report = versionPath(item.attempt_id, "report");
        return <details key={item.attempt_id} className={styles.options}>
          <summary>Revision {item.revision} · {human(item.status)} · {item.source_sha256.slice(0, 12)}</summary>
          <div className={styles.actions}>
            {source && <a className="secondary-button" href={apiBase + url + source} download>Source ZIP</a>}
            {report && reportAvailable(item.source_sha256) && <a className="secondary-button" href={apiBase + url + report} download>Report</a>}
            {item.downloadable && <a className="secondary-button" href={apiBase + url + "/builds/web?attempt_id=" + encodeURIComponent(item.attempt_id)} download>Verified web build</a>}
          </div>
          <Content value={item.checks} />
        </details>;
      })}
    </section>}
  </div>;
}

function Feed({ run }: { run: FactoryRun }) {
  return <section className={styles.panel}><h2>Activity feed</h2>
    {run.events.length ? <ol className={styles.feed}>{[...run.events].reverse().map((event, index) =>
      <li key={event.id || `${event.timestamp}-${index}`}>
        <time dateTime={event.timestamp}>{displayTime(event.timestamp)}</time>
        <div><strong>{human(event.event_type)}</strong><p>{event.content}</p>
          <small>{[event.from_agent, event.to_agent && `to ${event.to_agent}`, event.task_id].filter(Boolean).join(" · ")}</small></div>
      </li>)}</ol> : <p className={styles.empty}>No events have been recorded.</p>}
  </section>;
}

function Telemetry({ run, workers }: { run: FactoryRun; workers?: Workers }) {
  const m = run.metrics;
  const rows: [string, string | undefined][] = [
    ["Coordinators online", workers?.coordinator.online.toLocaleString()],
    ["Build workers online", workers?.builder.online.toLocaleString()],
    ["Agent runs", m?.agent_runs?.toLocaleString()], ["Queued tasks", m?.queued_tasks?.toLocaleString()],
    ["Task retries", m?.retries?.toLocaleString()],
    ["Mean agent execution time", m?.avg_execution_seconds != null ? `${number(m.avg_execution_seconds)} s` : undefined],
    ["Mean model latency", m?.avg_model_latency_ms != null ? `${number(m.avg_model_latency_ms)} ms` : undefined],
    ["Tokens reserved", m?.reserved_tokens?.toLocaleString()],
    ["Unconfirmed tokens", m?.unconfirmed_tokens?.toLocaleString()],
    ["Builds passed", m?.builds_attempted ? `${m.builds_passed ?? 0} / ${m.builds_attempted}` : undefined],
    ["Peak deployment GPU utilisation", m?.gpu_utilisation != null ? `${number(m.gpu_utilisation)}%` : undefined],
  ];
  const recorded = rows.filter((row): row is [string, string] => row[1] !== undefined);
  return recorded.length ? <details className={styles.options}><summary>Worker and run metrics</summary>
    <dl className={styles.details}>{recorded.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
  </details> : null;
}

export function RunView({ project, id, initialWorkers, onUpdate }: { project: string; id: string; initialWorkers?: Workers; onUpdate: (summary: FactoryRun) => void }) {
  const [run, setRun] = useState<FactoryRun | null>(null);
  const [tab, setTab] = useState<Tab>("Overview");
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [instruction, setInstruction] = useState("");
  const [targets, setTargets] = useState<Platform[]>([]);
  const [error, setError] = useState("");
  const [connection, setConnection] = useState("");
  const [refresh, setRefresh] = useState(0);
  const mounted = useRef(true);
  const url = `${projectPath(project)}/${encodeURIComponent(id)}`;

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    if (busy) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let stream: EventSource | undefined;
    let pending = false;
    let refreshQueued = false;

    function schedule(delay: number) {
      clearTimeout(timer);
      timer = setTimeout(load, delay);
    }

    // The event only invalidates a snapshot. Approval state, build status and
    // download URLs always come from the authenticated run endpoint.
    function onEvent() {
      if (refreshQueued || abort.signal.aborted) return;
      refreshQueued = true;
      if (!pending) schedule(1000);
    }

    async function load() {
      pending = true;
      refreshQueued = false;
      let delay = 2500;
      try {
        const state = await api<FactoryRun>(url, { signal: abort.signal });
        if (abort.signal.aborted) return;
        setRun(state); onUpdate(state); setConnection("");
        if (!eligibility(state.status).pause) {
          stream?.close();
          stream = undefined;
          delay = 14000;
        } else if (typeof EventSource !== "undefined") {
          if (!stream) {
            const after = eventCursor(state.events);
            stream = new EventSource(apiBase + url + "/events?after=" + after, { withCredentials: true });
            stream.addEventListener("factory", onEvent);
          }
          // Keep polling when the browser or a proxy cannot sustain SSE.
          if (stream.readyState === EventSource.OPEN) delay = 12000;
        }
      } catch (failure) {
        if (abort.signal.aborted) return;
        setConnection(failure instanceof Error ? failure.message : "Could not refresh this run.");
        if (failure instanceof ApiError && (failure.status === 401 || failure.status === 404)) {
          stream?.close();
          clearTimeout(timer);
          setRun(null);
          return;
        }
        delay = 6000;
      }
      pending = false;
      if (!abort.signal.aborted) schedule(refreshQueued ? 1000 : delay);
    }
    void load();
    return () => { abort.abort(); stream?.close(); clearTimeout(timer); };
  }, [url, refresh, busy, onUpdate]);

  async function control(body: Control) {
    if (busy) return;
    if (body.action === "cancel" && !window.confirm("Cancel this development run and stop its active work?")) return;
    if (body.action === "stop_task" && !window.confirm("Stop this task? Tasks that depend on it may become blocked.")) return;
    setBusy(true); setError("");
    try {
      const updated = await api<FactoryRun>(url + "/control", { method: "POST", body: JSON.stringify(body) });
      if (!mounted.current) return;
      setRun(updated); onUpdate(updated);
      if (body.action === "revise" || body.action === "pause") { setEditing(false); setInstruction(""); }
    } catch (failure) {
      if (mounted.current) setError(failure instanceof Error ? failure.message : "The control request failed.");
    } finally { if (mounted.current) setBusy(false); }
  }

  function revise(event: FormEvent) {
    event.preventDefault();
    if (instruction.trim() && targets.length) void control({ action: "revise", instruction: instruction.trim(), platforms: targets });
  }

  if (!run) return <div className={styles.panel} role="status">{connection || "Loading run…"}{connection && <button className="secondary-button" onClick={() => setRefresh(n => n + 1)}>Retry connection</button>}</div>;
  const allowed = eligibility(run.status);
  const webRequired = run.web_runtime === "node_server" || run.web_runtime === "typescript";
  const completed = run.metrics?.completed_tasks ?? run.tasks.filter(task => laneForComplete(task.status)).length;
  const active = run.metrics?.active_agents ?? run.agents.filter(agent => agent.status === "running").length;
  const workers = run.workers ?? initialWorkers;
  const waiting = waitingForWorker(run.status, workers);
  return <div className={styles.run}>
    <div className={styles.runHeading}><div><Status value={run.status} /><h2>Development run</h2></div>
      <button className="secondary-button" onClick={() => setRefresh(n => n + 1)} disabled={busy}><RotateCw size={14} />Refresh</button></div>
    {waiting && <p role="status">{waiting}</p>}
    {allowed.resume && <p role="status">Paused. Resume to restart unfinished work with the remaining budget.</p>}
    <dl className={styles.metrics}>
      <div><dt>Active agents</dt><dd>{active}</dd></div>
      <div><dt>Tasks completed</dt><dd>{completed}<small> / {run.tasks.length}</small></dd></div>
      <div><dt>Tokens used</dt><dd>{number(run.metrics?.tokens_used ?? run.tokens_used)}<small> / {number(run.token_budget)}</small></dd></div>
    </dl>
    <Telemetry run={run} workers={workers} />
    <div className={styles.actions}>
      {allowed.approve && <button className="primary-button" disabled={busy} onClick={() => void control({ action: "approve" })}>Approve plan</button>}
      {allowed.pause && <button className="secondary-button" disabled={busy} onClick={() => void control({ action: "pause" })}>Pause run</button>}
      {allowed.resume && <button className="primary-button" disabled={busy} onClick={() => void control({ action: "resume" })}>Resume run</button>}
      {allowed.retry && <button className="primary-button" disabled={busy} onClick={() => void control({ action: "retry" })}>Retry run</button>}
      {allowed.revise && <button className="secondary-button" disabled={busy} onClick={() => { setTargets(run.platforms); setEditing(!editing); }}>Revise requirements</button>}
      {allowed.cancel && <button className="secondary-button" disabled={busy} onClick={() => void control({ action: "cancel" })}>Cancel run</button>}
    </div>
    {editing && allowed.revise && <form className={`${styles.panel} ${styles.change}`} onSubmit={revise}>
      <label className={styles.field}>Instructions for the main agent<textarea required maxLength={4000} rows={3} value={instruction} onChange={e => setInstruction(e.target.value)} autoFocus/></label>
      <fieldset className={styles.targetField}><legend>Target platforms</legend><div className={styles.choices}>{platforms.map(platform => <label key={platform}>
        <input type="checkbox" checked={targets.includes(platform)} disabled={webRequired && platform === "web"}
          onChange={e => setTargets(current =>
          e.target.checked ? [...current, platform] : current.filter(item => item !== platform))} />{platformNames[platform]}</label>)}</div></fieldset>
      {webRequired && <p className={styles.empty}>The selected runtime requires a web target.</p>}
      <div className={styles.actions}><button className="primary-button" disabled={busy || !instruction.trim() || !targets.length}>Submit change</button>
        <button className="secondary-button" type="button" disabled={busy} onClick={() => setEditing(false)}>Dismiss</button></div>
    </form>}
    {error && <p role="alert" className={styles.error}>{error}</p>}
    {run.error && <p role="status" className={styles.error}>{run.error}</p>}
    {connection && <p role="status" className={styles.error}>Showing the last received update. {connection}</p>}
    <nav className={styles.tabs} aria-label="Run sections">{tabs.map(({ name, icon: Icon }) =>
      <button key={name} aria-pressed={tab === name} onClick={() => setTab(name)}><Icon size={15} />{name}</button>)}</nav>
    {tab === "Overview" && <Overview run={run} />}
    {tab === "Team and tasks" && <TeamPanel run={run} busy={busy} control={body => void control(body)} />}
    {tab === "Files" && <Files run={run} url={url} />}
    {tab === "Build centre" && <Builds run={run} url={url} />}
    {tab === "Activity" && <Feed run={run} />}
  </div>;
}

function laneForComplete(status: string) {
  return status === "completed" || status === "passed";
}
