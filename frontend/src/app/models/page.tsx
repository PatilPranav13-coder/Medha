"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ModelCatalog } from "@/lib/api";
import styles from "./models.module.css";

type Capability = { name: string; status: string; detail: string };
type Status = { version: string; model: ModelCatalog; capabilities: Capability[] };
type Event = { id: string; action: string; resource_type: string; status_code: number; created_at: string; request_id: string };

export default function ModelLab() {
  const [status, setStatus] = useState<Status | null>(null);
  const [events, setEvents] = useState<Event[]>([]);
  const [error, setError] = useState("");
  const [checking, setChecking] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    Promise.all([api<Status>("/api/capabilities", { signal: abort.signal }), api<Event[]>("/api/activity", { signal: abort.signal })])
      .then(([capabilities, activity]) => { setStatus(capabilities); setEvents(activity); })
      .catch((e) => { if (!abort.signal.aborted) setError(e.message); });
    return () => abort.abort();
  }, []);

  async function verify() {
    setChecking(true); setError("");
    try {
      await api("/api/models/verify", { method: "POST" });
      setStatus(await api<Status>("/api/capabilities"));
    } catch (e) { setError(e instanceof Error ? e.message : "Could not load the checkpoint."); }
    finally { setChecking(false); }
  }

  return <main className={styles.shell}>
    <header className={styles.header}><Link href="/" className={styles.brand}>nivaru<span>.</span></Link><nav aria-label="Lab navigation"><Link href="/papers">Research</Link><Link href="/lab">Compute</Link><Link href="/">Workspace ↗</Link></nav></header>
    <section className={styles.hero}><p className={styles.eyebrow}>MODEL LAB / SYSTEM RECORD</p><h1>Capability is measured.<br /><span>Progress is recorded.</span></h1><p>Inspect the model behind your work, the platform’s current capabilities, and the actions saved to your account.</p></section>
    {error && <div role="alert" className={styles.error}>{error} <Link href="/">Open workspace to sign in</Link></div>}
    {!status && !error && <p role="status">Loading your system record…</p>}
    {status && <>
      <section className={styles.model}>
        <div><p className={styles.eyebrow}>CONFIGURED MODEL</p><h2>{status.model.provider || "No provider"}</h2><p>{status.model.configured ? "Configuration is present. Inference and model quality are separate checks." : "Model configuration is incomplete. Research files and deterministic calculations remain available."}</p><div className={styles.tags}>{status.model.models.map((model) => <span key={model.id}>{model.name}</span>)}</div></div>
        <div className={styles.native}><h3>Native checkpoint</h3>{status.model.native ? <><p><strong>{status.model.native.status.replaceAll("_", " ")}</strong></p><p>{status.model.native.notice}</p>{status.model.native.parameters && <p>{status.model.native.parameters.toLocaleString()} parameters · {status.model.native.context_tokens} context tokens · {status.model.native.device}</p>}{status.model.native.checkpoint_sha256 && <code>{status.model.native.checkpoint_sha256}</code>}<button onClick={() => void verify()} disabled={checking || !status.model.native.configured}>{checking ? "Loading checkpoint…" : "Verify checkpoint loads"}</button></> : <p>Select the native provider and supply a compatible Nivaru checkpoint in deployment configuration. No weights are downloaded or trained by this page.</p>}</div>
      </section>
      {status.model.native?.format === "unified" && <section className={styles.card}>
        <h2>{status.model.native.profile === "local-prototype" ? "Installed local prototype" : "Installed research model"}</h2>
        <p>One checkpoint serves the workspace. For each question, Nivaru selects a decoder internally.</p>
        <ul>{Object.entries(status.model.native.expert_parameters ?? {}).map(([name, count]) =>
          <li key={name}>{name} decoder · {count.toLocaleString()} parameters</li>)}</ul>
        {status.model.native.planner_parameters !== undefined && <p>Science planner · {status.model.native.planner_parameters.toLocaleString()} learned coefficients</p>}
      </section>}
      <section><div className={styles.sectionHead}><h2>What this build can demonstrate</h2><span>v{status.version}</span></div><div className={styles.grid}>{status.capabilities.map((item) => <article key={item.name} className={styles.card}><span className={styles.status} data-ready={item.status === "implemented"}>{item.status.replaceAll("_", " ")}</span><h3>{item.name}</h3><p>{item.detail}</p></article>)}</div></section>
      <section className={styles.activity}><div className={styles.sectionHead}><h2>Your activity</h2><span>Latest {events.length} actions</span></div><p className={styles.muted}>Action metadata only. Passwords, messages, and document contents are excluded from this log.</p>{events.length ? <div className={styles.tableWrap}><table><thead><tr><th>Time</th><th>Action</th><th>Status</th><th>Request</th></tr></thead><tbody>{events.map((event) => <tr key={event.id}><td>{new Date(event.created_at).toLocaleString()}</td><td><code>{event.action}</code></td><td>{event.status_code}</td><td><code>{event.request_id.slice(0, 8)}</code></td></tr>)}</tbody></table></div> : <p>No activity yet. Create a project, upload a source or run an experiment to start a record.</p>}</section>
    </>}
  </main>;
}
