"use client";

import { ChevronDown, Pencil, Plus, Search, Trash2, X } from "lucide-react";
import { useState, type Dispatch, type FormEvent, type SetStateAction } from "react";
import { api, type Memory } from "@/lib/api";
import { Overlay } from "./workspace-ui";
import styles from "./memory-panel.module.css";

const kinds = {
  semantic: "Note", preference: "Preference", decision: "Decision",
  project_fact: "Project fact", episodic: "Past work", technical: "Technical reference",
};

function localDate(iso: string) {
  // SQLite timestamps originate in UTC but may arrive without the offset.
  const date = new Date(/[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : iso + "Z");
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
}

export type MemoryAction =
  | { type: "add"; project: string | null }
  | { type: "edit" | "delete"; memory: Memory };

export function MemoryPanel({ project, memories, open }: {
  project: string | null;
  memories: Memory[];
  open: (action: MemoryAction) => void;
}) {
  const [query, setQuery] = useState("");
  const term = query.trim().toLowerCase();
  // Filter by scope first. Even the result count must exclude other projects.
  const available = memories.filter(item => !item.project_id || item.project_id === project);
  const shown = term ? available.filter(item =>
    [item.label, item.content, kinds[item.kind]].some(value => value.toLowerCase().includes(term))
  ) : available;

  return <section className="context-section memory-section" aria-label="Saved memories">
    <div className="context-section-head">
      <div><span>MEMORY</span><small role="status">{term ? `${shown.length} of ${available.length}` : `${available.length} saved`}</small></div>
      <button type="button" className="small-icon-button" aria-label="Add memory" title="Add memory"
        aria-haspopup="dialog" onClick={() => open({ type: "add", project })}><Plus size={16} /></button>
    </div>
    {available.length === 0 ? <p className="context-footnote">
      {project ? "Save a fact for this project." : "Save preferences to use across conversations."}
    </p> : <>
      <label className={styles.search}>
        <Search size={14} />
        <input type="search" aria-label="Search memories" placeholder="Search memories" value={query}
          autoComplete="off" onChange={event => setQuery(event.target.value)} />
      </label>
      {shown.length === 0 && <p className="context-footnote">No memories match your search.</p>}
      <div className="memory-list">{shown.map(item => <details className={`memory-row ${styles.row}`} key={item.id}>
        <summary>
          <span><strong><bdi>{item.label}</bdi></strong>
            <small>{item.project_id ? "Project" : "Personal"} · {kinds[item.kind]}</small>
          </span>
          <ChevronDown size={16} />
        </summary>
        <p dir="auto">{item.content}</p>
        {item.valid_until && <small>Expiry · <time dateTime={item.valid_until}>{localDate(item.valid_until).replace("T", " ")}</time></small>}
        <div className={styles.actions}>
          <button type="button" aria-label={"Edit memory " + item.label} aria-haspopup="dialog"
            onClick={() => open({ type: "edit", memory: item })}><Pencil size={14} />Edit</button>
          <button type="button" aria-label={"Delete memory " + item.label} aria-haspopup="dialog"
            onClick={() => open({ type: "delete", memory: item })}><Trash2 size={14} />Delete</button>
        </div>
      </details>)}</div>
    </>}
  </section>;
}

// Mounted by the workspace so rotating a phone or closing a drawer cannot
// remount the form or change the destination of an edit.
export function MemoryDialog({ action, update, close }: {
  action: MemoryAction;
  update: Dispatch<SetStateAction<Memory[]>>;
  close: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const editing = action.type === "add" ? null : action.memory;
  const project = action.type === "add" ? action.project : action.memory.project_id;
  const deleting = action.type === "delete";
  const heading = deleting ? "Delete memory?" : editing ? "Edit memory" : "Add memory";

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const fields = new FormData(event.currentTarget);
    const field = (key: string) => String(fields.get(key) ?? "").trim();
    if (!deleting && (!field("label") || !field("content"))) return setError("Enter a label and a memory.");
    setBusy(true);
    setError("");
    try {
      if (action.type === "delete") {
        await api("/api/memories/" + action.memory.id, { method: "DELETE" });
        update(current => current.filter(item => item.id !== action.memory.id));
      } else {
        const saved = await api<Memory>(editing ? "/api/memories/" + editing.id : "/api/memories", {
          method: editing ? "PATCH" : "POST",
          body: JSON.stringify({
            project_id: project, label: field("label"), content: field("content"), kind: field("kind"),
            importance: Number(field("importance")),
            valid_until: field("expires") ? new Date(field("expires")).toISOString() : null,
          }),
        });
        update(current => [saved, ...current.filter(item => item.id !== saved.id)]);
      }
      close();
    } catch {
      setError(deleting ? "Could not delete this memory. Try again." : "Could not save the memory. Check your entries and try again.");
      setBusy(false);
    }
  }

  return <Overlay name={heading} side="center" close={() => { if (!busy) close(); }}>
    <form className={`modal-card memory-form ${styles.editor}`} onSubmit={submit} aria-busy={busy}>
      <div className="modal-head">
        <div><span className="chat-location">{project ? "This project only" : "Personal · All your conversations"}</span>
          <h2>{heading}</h2></div>
        <button className="icon-button" type="button" aria-label="Close memory dialog" disabled={busy} onClick={close}><X size={18} /></button>
      </div>
      {deleting ? <p>Remove “<bdi>{action.memory.label}</bdi>” from saved memories? The original chat will stay in your history.</p> :
        <fieldset disabled={busy}>
          <label>Label
            <input name="label" placeholder="Preferred units" autoComplete="off" required maxLength={120}
              defaultValue={editing?.label} />
          </label>
          <label>Memory
            <textarea name="content" placeholder="A preference or project fact to remember…" required rows={3}
              maxLength={4000} defaultValue={editing?.content} />
          </label>
          <label>Type
            <select name="kind" defaultValue={editing?.kind ?? "semantic"}>
              {Object.entries(kinds).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
          <details open={Boolean(editing?.valid_until)}>
            <summary>Importance and expiry</summary>
            <label>Importance (5 highest)
              <input name="importance" type="number" min={1} max={5} required defaultValue={editing?.importance ?? 3} />
            </label>
            <label>Expires at (local time, optional)
              <input name="expires" type="datetime-local" defaultValue={editing?.valid_until ? localDate(editing.valid_until) : ""} />
            </label>
          </details>
        </fieldset>}
      {error && <p role="alert" className="inline-error">{error}</p>}
      <div className="modal-actions">
        <button type="button" disabled={busy} className="secondary-button" onClick={close}>Cancel</button>
        <button type="submit" disabled={busy} className={deleting ? "primary-button confirm-delete" : "primary-button"}>
          {busy ? "Please wait…" : deleting ? "Delete memory" : editing ? "Save changes" : "Save memory"}
        </button>
      </div>
    </form>
  </Overlay>;
}
