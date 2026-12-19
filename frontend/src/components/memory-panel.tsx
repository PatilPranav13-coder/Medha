"use client";

import { Pencil, X } from "lucide-react";
import { useState, type Dispatch, type FormEvent, type SetStateAction } from "react";
import { api, type Memory } from "@/lib/api";

const kinds = {
  semantic: "Note", preference: "Preference", decision: "Decision",
  project_fact: "Project fact", episodic: "Past work", technical: "Technical reference",
};

function localDate(iso: string) {
  // SQLite timestamps originate in UTC but may arrive without the offset.
  const date = new Date(/[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : iso + "Z");
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
}

type Props = {
  project: string | null;
  memories: Memory[];
  update: Dispatch<SetStateAction<Memory[]>>;
};

export function MemoryPanel({ project, memories, update }: Props) {
  const [editing, setEditing] = useState<Memory | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const shown = memories.filter(item => !item.project_id || item.project_id === project);
  const scope = editing ? editing.project_id : project;

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const fields = new FormData(form);
    const field = (key: string) => String(fields.get(key) ?? "").trim();
    if (!field("label") || !field("content")) return setNotice("Enter a label and a memory.");
    setBusy(true);
    try {
      const saved = await api<Memory>(editing ? "/api/memories/" + editing.id : "/api/memories", {
        method: editing ? "PATCH" : "POST",
        body: JSON.stringify({
          project_id: scope, label: field("label"), content: field("content"), kind: field("kind"),
          importance: Number(field("importance")),
          valid_until: field("expires") ? new Date(field("expires")).toISOString() : null,
        }),
      });
      update(current => [saved, ...current.filter(item => item.id !== saved.id)]);
      form.reset();
      setEditing(null);
      setNotice("Memory saved.");
    } catch {
      setNotice("Could not save the memory. Check your entries and try again.");
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: string) {
    setBusy(true);
    try {
      await api("/api/memories/" + id, { method: "DELETE" });
      update(current => current.filter(item => item.id !== id));
      if (editing?.id === id) setEditing(null);
      setNotice("Memory removed.");
    } catch {
      setNotice("Could not remove this memory.");
    } finally {
      setBusy(false);
    }
  }

  return <section className="context-section memory-section">
    <div className="context-section-head"><div><span>MEMORY</span><small>{shown.length} saved</small></div></div>
    <form key={editing?.id ?? "new"} className="memory-form" onSubmit={save}>
      <small>{scope ? "This project only" : "All your conversations"}</small>
      <input name="label" placeholder="Label" aria-label="Memory label" required maxLength={120}
        defaultValue={editing?.label} />
      <textarea name="content" placeholder="A preference or project fact to remember…" aria-label="Memory content"
        required rows={3} maxLength={4000} defaultValue={editing?.content} />
      <select name="kind" aria-label="Memory type" defaultValue={editing?.kind ?? "semantic"}>
        {Object.entries(kinds).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
      </select>
      <details open={Boolean(editing?.valid_until)}>
        <summary>Importance and expiry</summary>
        <label>Importance (5 highest)
          <input name="importance" type="number" min={1} max={5} required defaultValue={editing?.importance ?? 3} />
        </label>
        <label>Expires at (local time, optional)
          <input name="expires" type="datetime-local" defaultValue={editing?.valid_until ? localDate(editing.valid_until) : ""} />
        </label>
      </details>
      <button disabled={busy}>{editing ? "Save changes" : "Save memory"}</button>
      {editing && <button type="button" disabled={busy} onClick={() => setEditing(null)}>Cancel edit</button>}
    </form>
    <span role="status" className="context-footnote">{notice}</span>
    <div className="memory-list">{shown.map(item => <div className="memory-row" key={item.id}>
      <div>
        <strong>{item.label}</strong>
        <p>{kinds[item.kind]} · {item.project_id ? "Project" : "Personal"}</p>
        {item.valid_until && <p>Expiry · {localDate(item.valid_until).replace("T", " ")}</p>}
        <p>{item.content}</p>
      </div>
      <button className="small-icon-button" disabled={busy} aria-label={"Edit memory " + item.label}
        onClick={() => { setEditing(item); setNotice(""); }}><Pencil size={13} /></button>
      <button className="small-icon-button" disabled={busy} aria-label={"Delete memory " + item.label}
        onClick={() => void remove(item.id)}><X size={13} /></button>
    </div>)}
    {!shown.length && <p className="context-footnote">Saved preferences stay under your control.</p>}</div>
  </section>;
}
