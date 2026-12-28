"use client";

import { useEffect, useState } from "react";
import { api, type Conversation } from "@/lib/api";
import { conversationContextRequest, documentPassageLink, fileCitationLink, type ConversationContext } from "@/lib/intelligence";
import styles from "./conversation-context.module.css";

type Props = { conversation: Conversation; busy: boolean; fileCount: number; onShowCitation: React.MouseEventHandler<HTMLAnchorElement> };

export function ConversationContextPanel({ conversation, busy, fileCount, onShowCitation }: Props) {
  const [open, setOpen] = useState(false);
  return <details className={styles.panel} onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Conversation context</summary>
    {open && (busy
      ? <p role="status">Waiting for the conversation to update…</p>
      : <ContextView key={conversation.updated_at + "/" + fileCount} conversation={conversation} onShowCitation={onShowCitation} />)}
  </details>;
}

function ContextView({ conversation, onShowCitation }: Pick<Props, "conversation" | "onShowCitation">) {
  const [data, setData] = useState<ConversationContext | null>(null);
  const [retry, setRetry] = useState(0);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    // This view unmounts on close, navigation and each new turn. Discard late
    // replies so a previous chat can never populate the new panel.
    const controller = new AbortController();
    const { path, init } = conversationContextRequest(conversation.id);
    api<ConversationContext>(path, { ...init, signal: controller.signal })
      .then(result => { if (!controller.signal.aborted) setData(result); })
      .catch(() => { if (!controller.signal.aborted) setError("Could not load this conversation’s context."); });
    return () => controller.abort();
  }, [conversation.id, retry]);

  async function changeSetting(enabled: boolean) {
    setSaving(true);
    try {
      const { path, init } = conversationContextRequest(conversation.id, enabled);
      setData(await api<ConversationContext>(path, init));
    } catch {
      // A lost response can still mean the server committed the change.
      setData(null);
      setError("Could not confirm the change. Reload to check the setting.");
    } finally {
      setSaving(false);
    }
  }

  if (error) return <>
    <p role="alert">{error}</p>
    <button type="button" onClick={() => { setError(""); setRetry(value => value + 1); }}>Reload context</button>
  </>;
  if (!data) return <p role="status">Loading conversation context…</p>;

  const { enabled, summary, attachments } = data;
  return <>
    <h3>Older messages</h3>
    <p role="status">{saving ? "Saving…" : enabled
      ? "Nivaru may use excerpts from your older messages to help answer follow-up questions."
      : "Summaries are off for this conversation."}</p>
    {enabled && (summary
      ? <>
        <p>{summary.turns} older {summary.turns === 1 ? "turn" : "turns"} · Updated <time dateTime={summary.updated_at}>{summary.updated_at.slice(0, 10)}</time></p>
        <ul>{summary.lines.map((line, index) => <li key={index}><bdi>{line}</bdi></li>)}</ul>
      </>
      : <p>No summary yet.</p>)}
    <button type="button" disabled={saving} aria-describedby="summary-scope"
      onClick={() => void changeSetting(!enabled)}>
      {enabled ? (summary ? "Turn off and erase summary" : "Turn off summaries") : "Enable summaries"}
    </button>
    <p id="summary-scope">Your chat history, recent context and saved memories stay intact.</p>

    <h3>Files cited in replies</h3>
    {!attachments.length ? <p>No verified file citations here yet.</p> : <>
      <p>Up to 100 recent citations from this conversation.</p>
      {attachments.map(file => {
        const href = documentPassageLink(conversation.project_id, file);
        const citation = fileCitationLink(file);
        return <details key={file.message_id + "/" + file.source_number} className={styles.file}>
          <summary>
            <bdi>{file.filename}</bdi>
            <span>Source [{file.source_number}] · {file.page !== null && <>Page {file.page} · </>}Passage {file.chunk}</span>
          </summary>
          {citation && <a href={citation} onClick={onShowCitation}>Find citation in chat</a>}
          {href && <a href={href} target="_blank" rel="noopener noreferrer">Open passage in reader ↗</a>}
          <p>Passage SHA-256</p>
          <code>{file.sha256}</code>
        </details>;
      })}
    </>}
  </>;
}
