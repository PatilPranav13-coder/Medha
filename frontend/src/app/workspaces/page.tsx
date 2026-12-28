"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";

type Workspace = { id: string; name: string; kind: string; role: "owner" | "member" };
type Memberships = { workspaces: Workspace[]; csrf_token: string };

export default function Workspaces() {
  const [data, setData] = useState<Memberships | null>(null);
  const [workspaceId, setWorkspaceId] = useState("");
  const [token, setToken] = useState("");
  const [email, setEmail] = useState("");
  const [issued, setIssued] = useState("");
  const [status, setStatus] = useState("Loading workspaces…");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let active = true;
    api<Memberships>("/api/workspaces").then(result => {
      if (active) { setData(result); setStatus(""); }
    }).catch(error => {
      if (active) setStatus(error instanceof ApiError && error.status === 401 ? "Sign in to manage workspaces." : "Could not load workspaces.");
    });
    return () => { active = false; };
  }, []);

  const owners = data?.workspaces.filter(workspace => workspace.role === "owner") ?? [];
  const selected = workspaceId || owners[0]?.id;

  async function submit(event: FormEvent<HTMLFormElement>, action: "join" | "invite" | "revoke") {
    event.preventDefault();
    if (!data || busy) return;
    setBusy(true); setStatus(""); setIssued("");
    try {
      const headers = { "X-CSRF-Token": data.csrf_token };
      if (action === "join") {
        await api("/api/workspaces/join", { method: "POST", headers, body: JSON.stringify({ token: token.trim() }) });
        setToken(""); setData(await api<Memberships>("/api/workspaces")); setStatus("Workspace joined.");
      } else {
        const result = await api<{ token?: string }>(`/api/workspaces/${selected}/invitations`, {
          method: action === "invite" ? "POST" : "DELETE", headers, body: JSON.stringify({ email }),
        });
        setIssued(result.token ?? "");
        setStatus(action === "invite" ? "Share this code privately with the recipient. It expires in seven days." : "Invitation revoked.");
      }
    } catch (error) { setStatus(error instanceof Error ? error.message : "The request failed."); }
    finally { setBusy(false); }
  }

  return <main className="auth-screen"><section className="auth-card workspace-settings">
    <Link href="/">← Back to Nivaru</Link><h1>Workspaces</h1>
    {data && <>
      {data.workspaces.length ? <ul>{data.workspaces.map(w => <li key={w.id}>{w.name} · {w.kind} · {w.role}</li>)}</ul> :
        <p>You haven’t joined a lab or enterprise workspace yet.</p>}
      <form className="auth-form" onSubmit={event => void submit(event, "join")}>
        <label>Workspace invitation<input name="invitation" value={token} onChange={e => setToken(e.target.value)} autoComplete="off" required maxLength={128} /></label>
        <button className="primary-button" disabled={busy}>Join workspace</button>
      </form>
      {owners.length > 0 && <form className="auth-form" onSubmit={event => {
        const button = (event.nativeEvent as SubmitEvent).submitter as HTMLButtonElement | null;
        void submit(event, button?.value === "revoke" ? "revoke" : "invite");
      }}>
        <label>Workspace you manage<select value={selected} onChange={e => { setWorkspaceId(e.target.value); setIssued(""); }}>{owners.map(w => <option key={w.id} value={w.id}>{w.name}</option>)}</select></label>
        <label>Recipient email<input type="email" value={email} onChange={e => { setEmail(e.target.value); setIssued(""); }} required /></label>
        <button disabled={busy} className="primary-button">Create invitation</button>
        <button disabled={busy} value="revoke" className="secondary-button">Revoke invitation</button>
      </form>}
    </>}
    <p role="status">{status}</p>
    {issued && <label>Private invitation code<input readOnly value={issued} onFocus={e => e.currentTarget.select()} /></label>}
  </section></main>;
}
