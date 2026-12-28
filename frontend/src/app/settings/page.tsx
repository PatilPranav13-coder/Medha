"use client";

import { ArrowLeft, CreditCard, Download, LogOut, MessageSquareText, Shield, UserRound } from "lucide-react";
import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { api, apiBase, ApiError } from "../../lib/api";
import "./settings.css";

interface Account {
  email: string;
  display_name: string;
  response_preferences: string;
  share_new_messages: boolean;
  pending_messages: number;
  conversations: number;
  messages: number;
}

interface Subscription {
  plan: "free" | "supporter";
  status: string;
  cancel_at_period_end: boolean;
  checkout_available: boolean;
  portal_available: boolean;
}

function detail(error: unknown) {
  return error instanceof Error ? error.message : "This request could not be completed.";
}

const sections = [
  { id: "profile", label: "Profile", icon: UserRound },
  { id: "subscription", label: "Subscription", icon: CreditCard },
  { id: "history", label: "Chat storage", icon: MessageSquareText },
  { id: "privacy", label: "Data and privacy", icon: Shield },
];

export default function SettingsPage() {
  const [account, setAccount] = useState<Account | null>(null);
  const [name, setName] = useState("");
  const [preferences, setPreferences] = useState("");
  const [plan, setPlan] = useState<Subscription | null>(null);
  const [error, setError] = useState("");
  const [billingError, setBillingError] = useState("");
  const [feedback, setFeedback] = useState({ section: "", text: "" });
  const [busy, setBusy] = useState("");
  const [pendingSharing, setPendingSharing] = useState<boolean | null>(null);
  const [confirmLogout, setConfirmLogout] = useState(false);
  const [signedOut, setSignedOut] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    const theme = localStorage.getItem("medha-theme");
    if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
    api<Account>("/api/account", { signal: abort.signal }).then(data => {
      setAccount(data);
      setName(data.display_name);
      setPreferences(data.response_preferences);
    }).catch(err => {
      if (abort.signal.aborted) return;
      if (err instanceof ApiError && err.status === 401) setSignedOut(true);
      else setError(detail(err));
    });
    api<Subscription>("/api/account/subscription", { signal: abort.signal })
      .then(setPlan).catch(err => { if (!abort.signal.aborted) setBillingError(detail(err)); });
    return () => abort.abort();
  }, []);

  async function perform(section: string, action: () => Promise<void>) {
    setBusy(section);
    setFeedback({ section, text: "" });
    try { await action(); }
    catch (err) { setFeedback({ section, text: detail(err) }); }
    finally { setBusy(""); }
  }

  function save(event: FormEvent) {
    event.preventDefault();
    void perform("profile", async () => {
      const data = await api<Pick<Account, "display_name" | "response_preferences">>("/api/account/profile", {
        method: "PATCH", body: JSON.stringify({ display_name: name, response_preferences: preferences }),
      });
      setName(data.display_name);
      setPreferences(data.response_preferences);
      setAccount(current => current && { ...current, ...data });
      setFeedback({ section: "profile", text: "Profile saved." });
    });
  }

  function share(enabled: boolean) {
    void perform("privacy", async () => {
      setPendingSharing(enabled);
      try {
        await api("/api/account/contributions", { method: "PATCH", body: JSON.stringify({ enabled }) });
        setAccount(current => current && { ...current, share_new_messages: enabled,
          pending_messages: enabled ? current.pending_messages : 0 });
        setFeedback({ section: "privacy", text: enabled ? "New personal messages will enter the review pool." : "Sharing is off. Your pending contributions have been withdrawn." });
      } finally {
        setPendingSharing(null);
      }
    });
  }

  function billing(action: "checkout" | "portal") {
    void perform("subscription", async () => {
      const session = await api<{ url: string }>(`/api/account/subscription/${action}`, { method: "POST" });
      window.location.assign(session.url);
    });
  }

  function notice(section: string) {
    return <span className="account-notice" role="status">{feedback.section === section ? feedback.text : ""}</span>;
  }

  return <main className="account-page">
    <aside className="account-nav">
      <Link href="/" className="account-back"><ArrowLeft size={16} /> Workspace</Link>
      <nav aria-label="Account settings">
        {sections.map(({ id, label, icon: Icon }) => <a href={`#${id}`} key={id}><Icon size={16} />{label}</a>)}
      </nav>
    </aside>
    <div className="account-content">
      <header><h1>Account settings</h1>{account && <p>{account.email}</p>}</header>
      {!account ? <div role="status">{signedOut ? <Link href="/">Sign in to manage your account</Link> : error || "Loading account…"}</div> : <>
        <section id="profile">
          <h2>Profile</h2>
          <form className="project-form" onSubmit={save}>
            <label>Preferred name<input maxLength={80} value={name} onChange={e => setName(e.target.value)} placeholder="What should Nivaru call you?" /></label>
            <label>Response preferences<textarea maxLength={2000} rows={3} value={preferences} onChange={e => setPreferences(e.target.value)} placeholder="For example, use SI units and show the derivation." /></label>
            <div className="account-actions"><button className="primary-button" disabled={!!busy || (name === account.display_name && preferences === account.response_preferences)}>Save profile</button>{notice("profile")}</div>
          </form>
        </section>
        <section id="subscription">
          <h2>Subscription</h2>
          {plan ? <>
            <div className="account-plan"><strong>{plan.plan === "supporter" ? "Nivaru Supporter" : "Free workspace"}</strong>
              <span>{plan.cancel_at_period_end ? "Cancellation scheduled" : plan.status === "free" ? "Free" : plan.status.replaceAll("_", " ")}</span></div>
            <p>{plan.checkout_available ? "A recurring Supporter subscription helps fund Nivaru. Review the price and billing interval at checkout." :
              plan.portal_available ? "Manage your payment method, invoices and subscription in the billing portal." : "Paid subscriptions are unavailable on this deployment."}</p>
            <div className="account-actions">
              {plan.checkout_available && <button className="primary-button" disabled={!!busy} onClick={() => billing("checkout")}>View subscription offer</button>}
              {plan.portal_available && <button className="secondary-button" disabled={!!busy} onClick={() => billing("portal")}>Manage billing</button>}
              {notice("subscription")}
            </div>
          </> : <p role="status">{billingError || "Loading subscription…"}</p>}
        </section>
        <section id="history">
          <h2>Chat storage</h2>
          <dl className="account-stats"><div><dt>Saved conversations</dt><dd>{account.conversations.toLocaleString()}</dd></div><div><dt>Stored messages</dt><dd>{account.messages.toLocaleString()}</dd></div></dl>
          <p>Download your complete chat history as JSON Lines. Each message includes its conversation ID.</p>
          <a href={`${apiBase}/api/account/chats/export`} className="secondary-button" download><Download size={15} />Export chats</a>
        </section>
        <section id="privacy">
          <h2>Data and privacy</h2>
          <label className="account-switch"><span>Contribute my new personal messages</span><input type="checkbox" role="switch" aria-describedby="consent-detail" checked={pendingSharing ?? account.share_new_messages} disabled={!!busy} onChange={e => share(e.target.checked)} /></label>
          <p id="consent-detail">Turn this on to submit your own new messages from chats outside projects for review for possible model training. You can exclude individual messages in the composer. Enable sharing only for text you have permission to share. Project chats, files, preferences and AI replies stay outside the pool.</p>
          <p>{account.pending_messages.toLocaleString()} pending. Switching off withdraws all pending messages. Editing a message or deleting its chat also removes it from review.</p>
          {notice("privacy")}
          <div className="account-session"><h3>Sessions</h3>
            {confirmLogout ? <><p>End every Nivaru session for this account, including this one?</p><div className="account-actions">
              <button className="secondary-button" disabled={!!busy} onClick={() => setConfirmLogout(false)}>Keep sessions</button>
              <button className="primary-button" disabled={!!busy} onClick={() => void perform("sessions", async () => {
                await api("/api/account/sessions", { method: "DELETE" }); window.location.replace("/");
              })}>Sign out everywhere</button></div></> :
              <button className="secondary-button" disabled={!!busy} onClick={() => setConfirmLogout(true)}><LogOut size={15} />Sign out all devices</button>}
            {notice("sessions")}
          </div>
        </section>
      </>}
    </div>
  </main>;
}
