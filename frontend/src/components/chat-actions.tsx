import { useEffect, useRef, useState, type FormEvent, type RefObject } from "react";
import { ChevronDown, ChevronUp, LoaderCircle, Pencil, Search, Trash2, X } from "lucide-react";
import { api, type Conversation } from "@/lib/api";
import { Overlay } from "./workspace-ui";

export function ChatActions({ chat, projectName, close, onRename, onDelete }: {
  chat: Conversation;
  projectName?: string;
  close: () => void;
  onRename: (updated: Conversation) => void;
  onDelete: () => void;
}) {
  const [title, setTitle] = useState(chat.title);
  const [confirming, setConfirming] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const titleField = useRef<HTMLInputElement>(null);
  const cancelDelete = useRef<HTMLButtonElement>(null);
  const trimmed = title.trim();
  const canRename = trimmed.length > 0 && trimmed !== chat.title;

  useEffect(() => {
    if (confirming) cancelDelete.current?.focus();
    else {
      titleField.current?.focus();
      titleField.current?.select();
    }
  }, [confirming]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (saving || (!confirming && !canRename)) return;
    setSaving(true);
    setError("");
    try {
      const path = `/api/conversations/${chat.id}`;
      if (confirming) {
        await api(path, { method: "DELETE" });
        onDelete();
      } else {
        const updated = await api<Conversation>(path, { method: "PATCH", body: JSON.stringify({ title: trimmed }) });
        onRename(updated);
      }
      close();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not update this chat. Please try again.");
      setSaving(false);
    }
  }

  const heading = confirming ? "Delete this chat?" : "Manage chat";
  return <Overlay name={heading} side="center" close={() => { if (!saving) close(); }}>
    <form className="modal-card chat-actions" onSubmit={submit} aria-busy={saving}>
      <div className="modal-head">
        <div>
          <span className="chat-location">{projectName || (chat.project_id ? "Project chat" : "Personal chat")}</span>
          <h2>{heading}</h2>
        </div>
        <button type="button" aria-label="Close chat actions" className="icon-button" onClick={close} disabled={saving}><X size={18} /></button>
      </div>
      {confirming ? <p className="delete-explanation">“{chat.title}” and all its messages will be permanently deleted. This cannot be undone.</p>
        : <label>Chat name
          <input ref={titleField} value={title} onChange={event => setTitle(event.target.value)}
            required maxLength={180} disabled={saving} autoComplete="off" />
        </label>}
      {error && <p className="inline-error" role="alert">{error}</p>}
      <div className="modal-actions">
        {confirming ? <button key="keep" ref={cancelDelete} disabled={saving} className="secondary-button" type="button"
          onClick={() => { setConfirming(false); setError(""); }}>Keep chat</button>
          : <button key="remove" type="button" className="request-delete" disabled={saving}
            onClick={() => { setConfirming(true); setError(""); }}><Trash2 size={15} />Delete</button>}
        <button type="submit" disabled={saving || (!confirming && !canRename)}
          className={confirming ? "primary-button confirm-delete" : "primary-button"}>
          {saving ? <LoaderCircle className="spin" size={16} /> : confirming ? <Trash2 size={15} /> : <Pencil size={15} />}
          {confirming ? "Delete chat" : "Save name"}
        </button>
      </div>
    </form>
  </Overlay>;
}

// Search rendered text, including matches that cross syntax highlighting
// spans. Never search the toolbar, raw Markdown or hidden accessibility copy.
function findInThread(thread: HTMLElement, term: string) {
  const hits: Range[] = [];
  if (!term) return hits;
  const pattern = new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu");
  for (const message of thread.querySelectorAll(".message-content")) {
    const walker = document.createTreeWalker(message, NodeFilter.SHOW_TEXT);
    const pieces: { start: number; node: Text }[] = [];
    let text = "";
    while (walker.nextNode()) {
      const node = walker.currentNode as Text;
      if (!node.length || node.parentElement?.closest("button, .code-tools, .katex-mathml, dialog")) continue;
      pieces.push({ start: text.length, node });
      text += node.data;
    }
    let index = 0;
    for (const match of text.matchAll(pattern)) {
      const end = match.index + match[0].length;
      while (pieces[index + 1]?.start <= match.index) index++;
      const range = document.createRange();
      range.setStart(pieces[index].node, match.index - pieces[index].start);
      while (pieces[index + 1]?.start < end) index++;
      range.setEnd(pieces[index].node, end - pieces[index].start);
      hits.push(range);
    }
  }
  return hits;
}

export function FindInChat({ thread, close }: { thread: RefObject<HTMLDivElement | null>; close: () => void }) {
  const [hasQuery, setHasQuery] = useState(false);
  const [hits, setHits] = useState<Range[]>([]);
  const [index, setIndex] = useState(0);
  const field = useRef<HTMLInputElement>(null);

  useEffect(() => {
    field.current?.focus();
  }, []);

  useEffect(() => {
    const hit = hits[index];
    const scroll = thread.current;
    if (!hit || !scroll) return;
    const element = hit.startContainer.parentElement;
    const block = element?.closest(".message-content");
    block?.classList.add("search-target");
    if (typeof Highlight !== "undefined" && CSS.highlights) {
      CSS.highlights.set("nivaru-match", new Highlight(hit));
    }
    // Keep scrolling inside the transcript, even on a keyboard-sized viewport.
    const rect = hit.getBoundingClientRect();
    const view = scroll.getBoundingClientRect();
    scroll.scrollBy({ top: rect.top - view.top - (view.height - rect.height) / 2 });
    const code = element?.closest("pre");
    if (code) {
      const box = code.getBoundingClientRect();
      if (rect.left < box.left || rect.right > box.right) code.scrollLeft += rect.left - box.left - 12;
    }
    return () => {
      block?.classList.remove("search-target");
      CSS.highlights?.delete("nivaru-match");
    };
  }, [hits, index, thread]);

  function move(step: number) {
    if (hits.length) setIndex(current => (current + step + hits.length) % hits.length);
  }

  return <div className="thread-find" role="search" aria-label="Find in chat"
    onKeyDown={event => { if (event.key === "Escape" && !event.nativeEvent.isComposing) close(); }}>
    <Search size={17} />
    <input type="text" ref={field} aria-label="Find in chat" placeholder="Find in chat" autoComplete="off"
      onChange={event => {
        const term = event.target.value.trim();
        setHasQuery(!!term);
        setHits(thread.current ? findInThread(thread.current, term) : []);
        setIndex(0);
      }}
      onKeyDown={event => {
        if (event.nativeEvent.isComposing) return;
        if (event.key === "Enter") { event.preventDefault(); move(event.shiftKey ? -1 : 1); }
      }} />
    <span role="status">{hits.length ? `${index + 1} / ${hits.length}` : hasQuery ? "0 / 0" : ""}</span>
    <button className="icon-button" aria-label="Previous match" disabled={!hits.length} onClick={() => move(-1)}><ChevronUp size={18} /></button>
    <button className="icon-button" aria-label="Next match" disabled={!hits.length} onClick={() => move(1)}><ChevronDown size={18} /></button>
    <button className="icon-button" aria-label="Close find" onClick={close}><X size={18} /></button>
  </div>;
}
