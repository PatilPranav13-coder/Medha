import { ArrowRight, BookOpenText, Code2, MessageSquareText } from "lucide-react";
import type { Project } from "@/lib/api";
import type { LabTool, SearchMode, TaskDraft } from "@/lib/intelligence";
import { platformNames, platforms } from "../factory/types";
import { CalculationInputs, samples } from "../lab/inputs";
import styles from "./intelligence.module.css";

const examples = [
  { icon: MessageSquareText, text: "Explain what a transformer model is." },
  { icon: BookOpenText, text: "Research a new battery technology." },
  { icon: Code2, text: "Build a full-stack website." },
];

export function Examples({ choose, disabled }: { choose: (value: string) => void; disabled: boolean }) {
  return <aside className={styles.examples}>
    <h2>Try an example</h2>
    <p className={styles.hint}>Choose a starting point, then edit the request to fit your goal.</p>
    {examples.map(({ icon: Icon, text }) => <button key={text} type="button" disabled={disabled} onClick={() => choose(text)}>
      <Icon size={18} aria-hidden />{text}<ArrowRight size={15} aria-hidden />
    </button>)}
  </aside>;
}

export function Intake({ projects, draft, change, submit, busy }: {
  projects: Project[];
  draft: TaskDraft;
  change: (update: Partial<TaskDraft>) => void;
  submit: () => void;
  busy: boolean;
}) {
  function selectTool(id: LabTool | "") {
    change({ tool_id: id || null, inputs: id ? samples[id].inputs : {}, platforms: id ? ["web"] : draft.platforms });
  }
  return <form className={styles.panel} onSubmit={event => { event.preventDefault(); submit(); }}>
    <fieldset className={styles.stack} disabled={busy}>
      <label htmlFor="request" className={styles.title}>What do you want to do?</label>
      <textarea required id="request" rows={5} minLength={draft.tool_id ? 5 : 1} maxLength={draft.tool_id ? 2000 : 12000} value={draft.prompt} autoComplete="off"
        placeholder="Describe the outcome, any constraints and how to check the result."
        onChange={event => change({ prompt: event.target.value })} />
      <div className={styles.fields}>
        <label>Project<select value={draft.project_id ?? ""} required={!!draft.tool_id}
          onChange={event => change({ project_id: event.target.value || null })}>
          <option value="">No project</option>
          {projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        <label>Public search<select value={draft.search_mode} onChange={event => change({ search_mode: event.target.value as SearchMode })}>
          <option value="off">Off</option><option value="auto">Automatic</option><option value="always">Always</option>
        </select></label>
      </div>
      {draft.search_mode !== "off" && <p className={styles.hint}>Search may send query terms to external sources.</p>}
      <details className={styles.more}>
        <summary>Lab inputs and app platforms</summary>
        <p className={styles.hint}>Select a project for a calculation, simulation or app. Lab inputs start with example values. Review them before continuing.</p>
        <label>Lab calculation<select value={draft.tool_id || ""} onChange={event => selectTool(event.target.value as LabTool | "")}>
          <option value="">None</option><option value="dc_resistor">DC resistor</option>
          <option value="brayton_sweep">Ideal Brayton cycle sweep</option><option value="decay_ode">Exponential decay (ODE)</option>
        </select></label>
        {draft.tool_id ? <div className={styles.inputs}>
          <CalculationInputs toolId={draft.tool_id} inputs={draft.inputs} setInputs={inputs => change({ inputs })} />
        </div> : <fieldset>
          <legend>App platforms</legend>
          <div className={styles.choices}>{platforms.map(id =>
            <label key={id}><input type="checkbox" checked={draft.platforms.includes(id)} onChange={event =>
              change({ platforms: event.target.checked ? [...draft.platforms, id] : draft.platforms.filter(item => item !== id) })} />
              {platformNames[id]}</label>)}</div>
          {!draft.platforms.length && <p role="alert" className={styles.error}>Choose at least one platform.</p>}
        </fieldset>}
      </details>
      {draft.tool_id && (draft.prompt.trim().length < 5 || draft.prompt.length > 2000) &&
        <p className={styles.hint}>Lab requests must contain 5 to 2,000 characters.</p>}
      <div className={styles.row}>
        <button className="primary-button" disabled={busy || !draft.prompt.trim() || !draft.platforms.length ||
          (!!draft.tool_id && (draft.prompt.trim().length < 5 || draft.prompt.length > 2000))}>
          {busy ? "Planning…" : "Preview plan"}<ArrowRight size={16} aria-hidden />
        </button>
        <span className={styles.hint}>{draft.prompt.length.toLocaleString("en")} / {draft.tool_id ? "2,000" : "12,000"}</span>
      </div>
    </fieldset>
  </form>;
}
