import { useState, type FormEvent } from "react";
import { ArrowUpRight } from "lucide-react";
import { type Brief, type Catalog, type Platform, platformNames, platforms } from "./types";
import styles from "./factory.module.css";

export function BriefForm({ catalog, submit, busy }: {
  catalog: Catalog; submit: (brief: Brief) => void; busy: boolean;
}) {
  const [description, setDescription] = useState("");
  const [targets, setTargets] = useState<Platform[]>(["web"]);
  const [maxParallel, setMaxParallel] = useState(3);
  const [tokenBudget, setTokenBudget] = useState(32000);
  const [typed, setTyped] = useState(false);
  const [model, setModel] = useState("");

  function start(event: FormEvent) {
    event.preventDefault();
    if (description.trim().length < 10 || !targets.length || busy || !catalog.enabled) return;
    submit({ description: description.trim(), platforms: targets, max_parallel: maxParallel,
      token_budget: tokenBudget, ...(typed && targets.includes("web") ? {web_runtime: "typescript"} : {}), ...(model ? { model } : {}) });
  }
  const profiles = catalog.models;

  return <form className={`${styles.panel} ${styles.brief}`} onSubmit={start}>
    <h2>New app brief</h2>
    <label className={styles.field}>What should Medha build?
      <textarea required minLength={10} maxLength={12000} rows={5} value={description} onChange={e => setDescription(e.target.value)}
        placeholder="Describe the users, features and what a working application should do." />
    </label>
    <fieldset className={styles.targetField}>
      <legend>Target platforms</legend>
      <div className={styles.choices}>{platforms.map(platform => <label key={platform}>
        <input type="checkbox" checked={targets.includes(platform)} onChange={e => {
          setTargets(current => e.target.checked ? [...current, platform] : current.filter(item => item !== platform));
        }} />{platformNames[platform]}
      </label>)}</div>
    </fieldset>
    {targets.includes("web") && <label className={styles.field}>Web runtime
      <select value={typed ? "typescript" : "auto"} onChange={e => setTyped(e.target.value === "typescript")}>
        <option value="auto">Automatic</option>
        <option value="typescript">TypeScript client and Python API</option>
      </select>
      {typed && <small>Requires both offline build images. Medha will compile the client, run both test suites and check the served app.</small>}
    </label>}
    <details className={styles.options}><summary>Model and resource limits</summary>
      <div className={styles.optionGrid}>
        <label className={styles.field}>Model
          <select value={model} onChange={e => setModel(e.target.value)}>
            <option value="">Automatic routing</option>
            {profiles.map(item => <option key={item.id} value={item.id}>{item.model} ({item.id})</option>)}
          </select>
        </label>
        <label className={styles.field}>Concurrent agents<input type="number" required min={1} max={8} step={1} value={maxParallel || ""} onChange={e => setMaxParallel(Number(e.target.value))} /></label>
        <label className={styles.field}>Token budget<input type="number" required min={1024} max={200000} step={1} value={tokenBudget || ""} onChange={e => setTokenBudget(Number(e.target.value))} /></label>
      </div>
    </details>
    {!catalog.enabled && <p role="status" className={styles.empty}>Factory execution is disabled on this deployment. An operator can enable the agent runtime and start the factory workers.</p>}
    <div className={styles.actions}>
      <button className="primary-button" disabled={busy || !catalog.enabled || description.trim().length < 10 || !targets.length}>
        {busy ? "Submitting brief…" : "Send to main agent"}<ArrowUpRight size={15} />
      </button>
    </div>
  </form>;
}
