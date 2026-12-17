"use client";

import {
  Activity,
  ArrowUp,
  Atom,
  BookOpenText,
  Check,
  ChevronLeft,
  ChevronRight,
  Code2,
  Copy,
  FileCode2,
  FilePlus2,
  FileText,
  FolderKanban,
  GitBranch,
  Layers3,
  Library,
  LoaderCircle,
  LogOut,
  Menu,
  MessageSquareText,
  Moon,
  MoreHorizontal,
  Pencil,
  Plus,
  Search,
  Send,
  Settings2,
  Sparkles,
  Sun,
  Trash2,
  Waypoints,
  X,
} from "lucide-react";
import Link from "next/link";
import { conversationModel, isRecordId } from "@/lib/intelligence";
import { supportedFiles } from "../app/library/types";
import React, { FormEvent, useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import ReactMarkdown, { Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import {
  api,
  apiBase,
  Conversation,
  DocumentFile,
  Memory,
  Message,
  BuildTarget,
  Mode,
  ModelCatalog,
  Project,
  Source,
  User,
  streamPost,
} from "@/lib/api";

import { citationParts, remarkCitations } from "@/lib/citation-links.mjs";

const MODE_INFO: { id: Mode; name: string; summary: string; icon: typeof Code2 }[] = [
  { id: "code", name: "Code", summary: "Write, debug and understand software.", icon: Code2 },
  { id: "research", name: "Research", summary: "Explore papers and technical sources.", icon: BookOpenText },
  { id: "architecture", name: "Architecture", summary: "Shape systems, APIs and diagrams.", icon: Layers3 },
  { id: "engineering", name: "Engineering", summary: "Calculate DC circuit quantities or discuss technical models.", icon: Atom },
];

const MARKDOWN_COMPONENTS: Components = {
  a: ({ href, children }) => href?.startsWith("#source-") ? <a href={href}>{children}</a> : <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
  img: ({ alt }) => <span>{alt || "Image"}</span>,
  pre: ({ children, ...props }) => <pre className="code-frame" {...props}>{children}</pre>,
};

function formatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
}

function shortSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function Workspace() {
  const [user, setUser] = useState<User | null>(null);
  const [checkingSession, setCheckingSession] = useState(true);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [notice, setNotice] = useState<{ version: string; notice: string } | null>(null);
  const [consent, setConsent] = useState(false);
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authError, setAuthError] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [projects, setProjects] = useState<Project[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [mode, setMode] = useState<Mode>("code");
  const [buildTarget, setBuildTarget] = useState<BuildTarget>("auto");
  const [catalog, setCatalog] = useState<ModelCatalog>({ provider: "", configured: false, models: [] });
  const [modelName, setModelName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [includeInPool, setIncludeInPool] = useState(true);
  const [searchMode, setSearchMode] = useState<"off" | "auto" | "always">("off");
  const [isStreaming, setIsStreaming] = useState(false);
  const [isPreparing, setIsPreparing] = useState(false);
  const preparing = useRef(false);
  const busy = isStreaming || isPreparing;
  const navigationEpoch = useRef(0);
  const [streamMessageId, setStreamMessageId] = useState<string | null>(null);
  const [streamError, setStreamError] = useState("");
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [searchText, setSearchText] = useState("");
  const [historyPage, setHistoryPage] = useState(0);
  const [historyResult, setHistoryResult] = useState<{ key: string; items: Conversation[]; error: string } | null>(null);
  const [documents, setDocuments] = useState<DocumentFile[]>([]);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [memoryDraft, setMemoryDraft] = useState("");
  const [memoryLabel, setMemoryLabel] = useState("");
  const [projectDialog, setProjectDialog] = useState(false);
  const [projectName, setProjectName] = useState("");
  const [projectDescription, setProjectDescription] = useState("");
  const [projectInstructions, setProjectInstructions] = useState("");
  const [rightOpen, setRightOpen] = useState(() => typeof window !== "undefined" && !window.matchMedia("(max-width: 980px)").matches);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [authNotice, setAuthNotice] = useState("");
  const [sidebarError, setSidebarError] = useState("");
  const streamAbort = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const activeProject = projects.find((project) => project.id === activeProjectId) || null;
  const activeConversation = conversations.find((item) => item.id === activeConversationId) || null;
  const pageSize = 30;
  const term = searchText.trim();
  const historyKey = JSON.stringify([user?.id, activeProjectId, term, historyPage]);
  const isRecent = !term && !activeProjectId && historyPage === 0;
  const matchingHistory = historyResult?.key === historyKey ? historyResult : null;
  const historyItems = isRecent ? conversations : matchingHistory?.items || [];
  const visibleConversations = historyItems.slice(0, pageSize);

  useEffect(() => {
    if (!user || isRecent) return;
    const controller = new AbortController();
    const filters = { q: term, limit: pageSize + 1, offset: historyPage * pageSize, project_id: activeProjectId };
    const timer = window.setTimeout(() => {
      api<Conversation[]>("/api/conversations/search", {
        method: "POST", signal: controller.signal, body: JSON.stringify(filters),
      })
        .then(items => setHistoryResult({ key: historyKey, items, error: "" }))
        .catch(error => {
          if (!controller.signal.aborted) setHistoryResult({ key: historyKey, items: [], error: error.message });
        });
    }, term ? 180 : 0);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [user, isRecent, activeProjectId, term, historyPage, historyKey, conversations]);

  const refreshWorkspace = useCallback(async () => {
    try {
      const [projectList, conversationList, modelCatalog, memoryList] = await Promise.all([
        api<Project[]>("/api/projects"),
        api<Conversation[]>("/api/conversations"),
        api<ModelCatalog>("/api/models"),
        api<Memory[]>("/api/memories"),
      ]);
      setProjects(projectList);
      setConversations(conversationList);
      setCatalog(modelCatalog);
      setMemories(memoryList);
      setModelName((current) => current || modelCatalog.models[0]?.id || "");
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not load your workspace.");
    }
  }, []);

  useEffect(() => {
    // At this breakpoint the side panel overlays the composer. Start collapsed
    // on a phone and reset only when crossing between the two layouts.
    const compact = window.matchMedia("(max-width: 980px)");
    const resize = (event: MediaQueryListEvent) => setRightOpen(!event.matches);
    compact.addEventListener("change", resize);
    return () => compact.removeEventListener("change", resize);
  }, []);

  useEffect(() => {
    const storedTheme = window.localStorage.getItem("medha-theme");
    if (storedTheme === "light" || storedTheme === "dark") {
      window.requestAnimationFrame(() => setTheme(storedTheme));
    }
    api<User>("/api/auth/me")
      .then((currentUser) => {
        setUser(currentUser);
        return refreshWorkspace();
      })
      .catch(() => setUser(null))
      .finally(() => setCheckingSession(false));
  }, [refreshWorkspace]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("medha-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (!activeProjectId) {
      return;
    }
    let active = true;
    Promise.all([
      api<DocumentFile[]>(`/api/projects/${activeProjectId}/documents`),
      api<Memory[]>("/api/memories"),
    ]).then(([files, memoryList]) => {
      if (!active) return;
      setDocuments(files);
      setMemories(memoryList);
    }).catch((error) => {
      if (active) setSidebarError(error instanceof Error ? error.message : "Could not load project context.");
    });
    return () => { active = false; };
  }, [activeProjectId]);

  const openConversation = async (conversation: Conversation) => {
    if (streamAbort.current || preparing.current) return;
    const epoch = ++navigationEpoch.current;
    setMessages([]);
    setActiveConversationId(conversation.id);
    setIncludeInPool(true);
    setConversations(current => current.some(item => item.id === conversation.id) ? current : [...current, conversation]);
    if (activeProjectId !== conversation.project_id) setHistoryPage(0);
    setActiveProjectId(conversation.project_id);
    setDocuments([]);
    setMode(conversation.mode);
    setModelName(conversationModel(conversation.model_name, catalog.models));
    setMobileSidebarOpen(false);
    setStreamError("");
    setIsLoadingMessages(true);
    try {
      const loaded = await api<Message[]>(`/api/conversations/${conversation.id}/messages`);
      if (epoch === navigationEpoch.current) setMessages(loaded);
    } catch (error) {
      if (epoch === navigationEpoch.current) setStreamError(error instanceof Error ? error.message : "Could not load this conversation.");
    } finally {
      if (epoch === navigationEpoch.current) setIsLoadingMessages(false);
    }
  };

  const openLinkedConversation = useEffectEvent(openConversation);
  useEffect(() => {
    if (!user || checkingSession) return;
    const id = new URLSearchParams(window.location.search).get("conversation");
    if (!isRecordId(id)) return;
    const controller = new AbortController();
    // The linked conversation may be older than the first page of recent chats.
    api<Conversation>(`/api/conversations/${id}`, { signal: controller.signal })
      .then(item => { if (!controller.signal.aborted) return openLinkedConversation(item); })
      .catch(() => { if (!controller.signal.aborted) setSidebarError("This conversation is unavailable."); });
    return () => controller.abort();
  }, [checkingSession, user]);

  const startNewChat = () => {
    if (streamAbort.current || preparing.current) return;
    navigationEpoch.current++;
    setIsLoadingMessages(false);
    setIncludeInPool(true);
    setActiveConversationId(null);
    setMessages([]);
    setMode("code");
    setPrompt("");
    setStreamError("");
    setMobileSidebarOpen(false);
    window.setTimeout(() => inputRef.current?.focus(), 10);
  };

  const runStream = async (
    path: string,
    body: unknown,
    conversationId: string,
    temporaryId: string,
  ) => {
    const controller = new AbortController();
    streamAbort.current = controller;
    setIsStreaming(true);
    setStreamMessageId(temporaryId);
    setStreamError("");
    try {
      await streamPost(path, body, {
        onDelta: (delta) => setMessages((current) => current.map((message) => message.id === temporaryId ? { ...message, content: message.content + delta } : message)),
        onDone: (event) => {
          setStreamMessageId(null);
          const sources = Array.isArray(event.sources) ? event.sources as Source[] : [];
          setMessages((current) => current.map((message) => message.id === temporaryId ? { ...message, sources, model_name: String(event.model || modelName), model_provider: String(event.model_provider || "") } : message));
        },
        onError: (message) => {
          setStreamMessageId(null);
          setStreamError(message);
          setMessages((current) => current.map((item) => item.id === temporaryId ? { ...item, content: item.content || `Medha could not finish: ${message}` } : item));
        },
      }, controller.signal);
      const savedConversations = await api<Conversation[]>("/api/conversations");
      setConversations(savedConversations);
    } catch (error) {
      if (controller.signal.aborted) {
        setStreamError("Generation stopped. Checking saved conversation history…");
      } else {
        const message = error instanceof Error ? error.message : "The model request failed.";
        setStreamError(message);
        setMessages((current) => current.map((item) => item.id === temporaryId ? { ...item, content: item.content || `Medha is not ready: ${message}` } : item));
      }
    } finally {
      setStreamMessageId(null);
      try {
        const saved = await api<Message[]>(`/api/conversations/${conversationId}/messages`);
        setMessages(saved);
      } catch { /* Keep the visible transcript if the history request fails. */ }
      streamAbort.current = null;
      setIsStreaming(false);
      inputRef.current?.focus();
    }
  };

  const sendMessage = async (event?: FormEvent) => {
    event?.preventDefault();
    const content = prompt.trim();
    if (!content || streamAbort.current || preparing.current || isLoadingMessages) return;
    preparing.current = true;
    setIsPreparing(true);
    setPrompt("");
    setStreamError("");
    let conversationId = activeConversationId;
    try {
      if (!conversationId) {
        const conversation = await api<Conversation>("/api/conversations", {
          method: "POST",
          body: JSON.stringify({ title: "New conversation", project_id: activeProjectId, mode, model_name: modelName || null }),
        });
        conversationId = conversation.id;
        setActiveConversationId(conversation.id);
        setConversations((current) => [conversation, ...current]);
      }
      const now = new Date().toISOString();
      const assistantId = `stream-${crypto.randomUUID()}`;
      setMessages((current) => [
        ...current,
        { id: `local-${crypto.randomUUID()}`, role: "user", content, model_name: modelName, input_tokens: null, output_tokens: null, sources: [], created_at: now },
        { id: assistantId, role: "assistant", content: "", model_name: modelName, input_tokens: null, output_tokens: null, sources: [], created_at: now },
      ]);
      await runStream(`/api/conversations/${conversationId}/messages`, {
        content, mode, model_name: modelName || null, search_mode: searchMode, build_target: buildTarget,
        contribute_to_pool: Boolean(user?.share_new_messages && !activeProjectId && includeInPool),
      }, conversationId, assistantId);
      setIncludeInPool(true);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not create the conversation.";
      setStreamError(message);
      setPrompt(content);
    } finally {
      preparing.current = false;
      setIsPreparing(false);
    }
  };

  const regenerate = async (message: Message) => {
    if (!activeConversationId || streamAbort.current || preparing.current || isLoadingMessages) return;
    setMessages((current) => current.map((item) => item.id === message.id ? { ...item, content: "", sources: [] } : item));
    await runStream(`/api/conversations/${activeConversationId}/messages/${message.id}/regenerate`, { search_mode: searchMode }, activeConversationId, message.id);
  };

  const resendEdited = async (message: Message, content: string) => {
    if (!activeConversationId || streamAbort.current || preparing.current || isLoadingMessages) return;
    preparing.current = true;
    setIsPreparing(true);
    try {
      await api<Message>(`/api/conversations/${activeConversationId}/messages/${message.id}`, { method: "PATCH", body: JSON.stringify({ content }) });
      setMessages((current) => current.map((item) => item.id === message.id ? { ...item, content } : item));
      const assistantId = `stream-${crypto.randomUUID()}`;
      setMessages((current) => [...current.filter((item) => item.created_at <= message.created_at), { id: assistantId, role: "assistant", content: "", model_name: modelName, input_tokens: null, output_tokens: null, sources: [], created_at: new Date().toISOString() }]);
      await runStream(`/api/conversations/${activeConversationId}/messages/${message.id}/resend`, { search_mode: searchMode, model_name: modelName || null, mode, build_target: buildTarget }, activeConversationId, assistantId);
    } catch (error) {
      setStreamError(error instanceof Error ? error.message : "Could not resend the edited message.");
    } finally {
      preparing.current = false;
      setIsPreparing(false);
    }
  };

  const createProject = async (event: FormEvent) => {
    event.preventDefault();
    if (!projectName.trim()) return;
    try {
      const project = await api<Project>("/api/projects", {
        method: "POST",
        body: JSON.stringify({ name: projectName.trim(), description: projectDescription, instructions: projectInstructions }),
      });
      setProjects((current) => [project, ...current]);
      setActiveProjectId(project.id);
      setDocuments([]);
      setProjectDialog(false);
      setProjectName("");
      setProjectDescription("");
      setProjectInstructions("");
      setSidebarError("");
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not create the project.");
    }
  };

  const uploadFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !activeProjectId) return;
    const formData = new FormData();
    formData.set("file", file);
    try {
      const uploaded = await api<DocumentFile>(`/api/projects/${activeProjectId}/documents`, { method: "POST", body: formData });
      setDocuments((current) => [uploaded, ...current]);
      setSidebarError("");
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "File upload failed.");
    }
  };

  const removeDocument = async (documentId: string) => {
    if (!activeProjectId) return;
    try {
      await api(`/api/projects/${activeProjectId}/documents/${documentId}`, { method: "DELETE" });
      setDocuments((current) => current.filter((item) => item.id !== documentId));
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not delete this file.");
    }
  };

  const addMemory = async (event: FormEvent) => {
    event.preventDefault();
    if (!memoryLabel.trim() || !memoryDraft.trim()) return;
    try {
      const memory = await api<Memory>("/api/memories", {
        method: "POST",
        body: JSON.stringify({ label: memoryLabel.trim(), content: memoryDraft.trim(), project_id: activeProjectId }),
      });
      setMemories((current) => [memory, ...current]);
      setMemoryDraft("");
      setMemoryLabel("");
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not save that memory.");
    }
  };

  const deleteMemory = async (memoryId: string) => {
    try {
      await api(`/api/memories/${memoryId}`, { method: "DELETE" });
      setMemories((current) => current.filter((item) => item.id !== memoryId));
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not remove that memory.");
    }
  };

  const deleteConversation = async (conversation: Conversation) => {
    try {
      await api(`/api/conversations/${conversation.id}`, { method: "DELETE" });
      setConversations((current) => current.filter((item) => item.id !== conversation.id));
      if (activeConversationId === conversation.id) startNewChat();
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not delete this conversation.");
    }
  };

  const logout = async () => {
    if (streamAbort.current || preparing.current) return;
    navigationEpoch.current++;
    setIsLoadingMessages(false);
    setActiveConversationId(null);
    setActiveProjectId(null);
    setDocuments([]);
    setMemories([]);
    try {
      await api("/api/auth/logout", { method: "POST" });
      window.location.replace("/");
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Sign-out failed.");
    }
  };

  useEffect(() => {
    if (authMode !== "register") return;
    let active = true;
    api<{ version: string; notice: string }>("/api/auth/consent-notice").then(result => {
      if (active) setNotice(result);
    }).catch(() => {
      if (active) setAuthError("Could not load the signup notice. Return to sign in and try again.");
    });
    return () => { active = false; };
  }, [authMode]);

  const switchAuth = () => {
    setAuthMode(authMode === "login" ? "register" : "login");
    setAuthError(""); setConsent(false); setNotice(null);
  };

  const submitAuth = async (event: FormEvent) => {
    event.preventDefault();
    setAuthBusy(true);
    setAuthError("");
    try {
      const currentUser = await api<User>(`/api/auth/${authMode === "register" ? "register" : "login"}`, {
        method: "POST",
        body: JSON.stringify({ email: authEmail, password: authPassword,
          ...(authMode === "register" ? { consent, consent_version: notice?.version } : {}) }),
      });
      setUser(currentUser);
      setAuthPassword("");
      setAuthMode("login"); setNotice(null); setConsent(false);
      await refreshWorkspace();
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : "Sign-in failed.");
    } finally {
      setAuthBusy(false);
    }
  };

  if (checkingSession) return <div className="boot-screen"><span className="brand-mark">M</span><LoaderCircle className="spin" size={18} /></div>;

  if (!user) {
    return (
      <main className="auth-screen">
        <section className="auth-card">
          <div className="auth-brand"><span className="brand-mark">M</span><span>medha<span className="brand-period">.</span></span></div>
          <div className="auth-kicker"><Activity size={14} /> TECHNICAL INTELLIGENCE WORKSPACE</div>
          <h1>{authMode === "register" ? "Create your Free account" : "Welcome back"}</h1>
          <p className="auth-copy">Think through code, research and systems in one focused place.</p>
          <form className="auth-form" onSubmit={submitAuth}>
            <label>Email address<input name="email" type="email" autoComplete="email" value={authEmail} onChange={(event) => setAuthEmail(event.target.value)} required /></label>
            <label>Password<input type="password" minLength={authMode === "register" ? 10 : 1} autoComplete={authMode === "register" ? "new-password" : "current-password"} value={authPassword} onChange={(event) => setAuthPassword(event.target.value)} required /></label>
            {authMode === "register" && <span className="field-hint">Use at least 10 characters.</span>}
            {authMode === "register" && <fieldset className="signup-consent">
              <legend>How Medha uses your data</legend>
              <p>{notice?.notice ?? "Loading signup notice…"}</p>
              <label><input type="checkbox" checked={consent} disabled={!notice} required onChange={event => setConsent(event.target.checked)} />I agree to this use of my data.</label>
            </fieldset>}
            {authError && <div className="inline-error" role="alert">{authError}</div>}
            <button className="primary-button auth-submit" disabled={authBusy || (authMode === "register" && (!notice || !consent))}>{authBusy ? <LoaderCircle size={16} className="spin" /> : null}{authMode === "register" ? "Start on Free" : "Sign in"}<ArrowUp size={15} /></button>
          </form>
          <p className="auth-switch">{authMode === "register" ? "Already have an account?" : "New to Medha?"} <button disabled={authBusy} onClick={() => void switchAuth()}>{authMode === "register" ? "Sign in" : "Create a Free account"}</button></p>
          <div className="auth-security"><span className="security-dot" /> Personal projects are private to your account.</div>
        </section>
      </main>
    );
  }

  const currentMode = MODE_INFO.find((item) => item.id === mode) || MODE_INFO[0];
  const ModeIcon = currentMode.icon;

  return (
    <main className="workspace-shell" data-sidebar-open={mobileSidebarOpen}>
      {mobileSidebarOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileSidebarOpen(false)} />}
      <aside className="sidebar">
        <div className="sidebar-head">
          <button className="wordmark" disabled={busy} onClick={startNewChat} aria-label="Medha home"><span className="brand-mark">M</span><span>medha<span className="brand-period">.</span></span><span className="version-tag">LAB</span></button>
          <button className="icon-button sidebar-close" onClick={() => setMobileSidebarOpen(false)} aria-label="Close sidebar"><X size={17} /></button>
        </div>
        <button className="new-chat-button" disabled={busy} onClick={startNewChat}><Plus size={16} /><span>New conversation</span><kbd>⌘ K</kbd></button>
        <label className="sidebar-search"><Search size={15} /><input value={searchText} maxLength={160} onChange={(event) => { setHistoryPage(0); setSearchText(event.target.value); }} placeholder="Search titles and messages" aria-label="Search conversations" /><kbd>/</kbd></label>
        <div className="sidebar-section-head"><span>MODES</span></div>
        <nav className="mode-nav" aria-label="Technical modes">
          {MODE_INFO.map((item) => {
            const Icon = item.icon;
            return <button key={item.id} className={`mode-nav-item ${mode === item.id ? "active" : ""}`} onClick={() => setMode(item.id)}><Icon size={16} /><span>{item.name}</span>{mode === item.id && <span className="nav-current" />}</button>;
          })}
        </nav>
        <Link href={activeProjectId ? `/intelligence?project=${encodeURIComponent(activeProjectId)}` : "/intelligence"} className="mode-nav-item"><Waypoints size={16} /><span>Medha Intelligence</span></Link>
        <Link href="/papers" className="mode-nav-item"><BookOpenText size={16} /><span>Paper Finder</span></Link>
        <Link href="/lab" className="mode-nav-item"><Atom size={16} /><span>Computational Lab</span></Link>
        <Link href={activeProjectId ? `/library?project=${activeProjectId}` : "/library"} className="mode-nav-item"><Library size={16} /><span>Project library</span></Link>
        <Link href={activeProjectId ? `/factory?project=${encodeURIComponent(activeProjectId)}` : "/factory"} className="mode-nav-item"><GitBranch size={16} /><span>App Developer</span></Link>
        <Link href="/studio" className="mode-nav-item"><Code2 size={16} /><span>Studio</span></Link>
        <Link href="/models" className="mode-nav-item"><Activity size={16} /><span>Model Lab & activity</span></Link>
        {catalog.gateway?.enabled && <Link href="/agent" className="mode-nav-item"><Activity size={16} /><span>Agent runs</span></Link>}
        <div className="sidebar-section-head projects-head"><span>PROJECTS</span><button onClick={() => setProjectDialog(true)} aria-label="Create project"><Plus size={15} /></button></div>
        <div className="project-list">
          <button className={`project-row ${activeProjectId === null ? "selected" : ""}`} disabled={busy} onClick={() => { setHistoryPage(0); setActiveProjectId(null); setDocuments([]); }}><FolderKanban size={15} /><span>All conversations</span></button>
          {projects.map((project) => <button key={project.id} className={`project-row ${activeProjectId === project.id ? "selected" : ""}`} disabled={busy} onClick={() => { setHistoryPage(0); setActiveProjectId(project.id); setDocuments([]); setActiveConversationId(null); setMessages([]); }}><span className="project-dot" /> <span>{project.name}</span><span className="project-count">{conversations.filter((item) => item.project_id === project.id).length}</span></button>)}
          {!projects.length && <p className="sidebar-empty">Create a project to keep files and conversations together.</p>}
        </div>
        <div className="sidebar-section-head recent-head"><span>RECENT</span><button aria-label="Refresh conversations" onClick={() => refreshWorkspace()}><MoreHorizontal size={16} /></button></div>
        <div className="conversation-list">
          {visibleConversations.map((conversation) => <div className={`conversation-row ${activeConversationId === conversation.id ? "selected" : ""}`} key={conversation.id}>
            <button disabled={busy} onClick={() => void openConversation(conversation)}><MessageSquareText size={14} /><span>{conversation.title}</span></button>
            <button className="row-delete" aria-label={`Delete ${conversation.title}`} disabled={busy} onClick={() => void deleteConversation(conversation)}><Trash2 size={13} /></button>
          </div>)}
          {!visibleConversations.length && <p role="status" className="sidebar-empty">{(!isRecent && !matchingHistory) ? "Searching history…" : matchingHistory?.error || (term ? "No conversations match your search." : "No saved conversations on this page.")}</p>}
          {(historyPage > 0 || historyItems.length > pageSize) && <div className="history-pager">
            <button type="button" disabled={historyPage === 0} onClick={() => setHistoryPage(page => page - 1)}>Previous</button>
            <span>Page {historyPage + 1}</span>
            <button type="button" disabled={historyItems.length <= pageSize} onClick={() => setHistoryPage(page => page + 1)}>Next</button>
          </div>}
        </div>
        {sidebarError && <p className="sidebar-error" role="status">{sidebarError}</p>}
        <div className="sidebar-footer">
          <Link className="account-identity" href="/settings" aria-label="Account settings"><span className="profile-avatar">{(user.display_name || user.email).slice(0, 1).toUpperCase()}</span><span className="profile-details"><strong>{user.display_name || user.email.split("@")[0]}</strong><small>{user.email}</small></span><ChevronRight size={14} /></Link>
          <div className="footer-tools">
            <Link className="profile-row" href="/workspaces" aria-label="Manage workspace memberships"><span>{user.plan === "free" ? "Free" : user.plan} · Workspaces</span><ChevronRight size={13} /></Link>
            <Link className="icon-button" title="Account settings" aria-label="Open settings" href="/settings"><Settings2 size={16} /></Link>
            <button className="icon-button" title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"} onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}</button>
            <button className="icon-button" title="Sign out" disabled={busy} onClick={() => void logout()}><LogOut size={16} /></button>
          </div>
        </div>
      </aside>

      <section className="center-column">
        <header className="topbar">
          <div className="topbar-left"><button className="icon-button mobile-menu" onClick={() => setMobileSidebarOpen(true)} aria-label="Open navigation"><Menu size={18} /></button><div className="mode-heading"><span className={`mode-icon mode-${mode}`}><ModeIcon size={15} /></span><div><div className="mode-title">Medha {currentMode.name}</div><div className="mode-subtitle">{activeProject ? activeProject.name : "Technical intelligence workspace"}</div></div></div></div>
          <div className="topbar-right"><span className={`provider-indicator ${catalog.configured ? "ready" : ""}`} title={catalog.configured ? `Configured provider: ${catalog.provider}; availability is checked when used` : "Configure an AI provider on the server"}><span />{catalog.configured ? catalog.provider : "Model setup needed"}</span><button className="icon-button" onClick={() => setRightOpen(!rightOpen)} title={rightOpen ? "Hide context panel" : "Show context panel"} aria-label="Toggle context panel" aria-expanded={rightOpen} aria-controls={rightOpen ? "workspace-context" : undefined}>{rightOpen ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}</button></div>
        </header>

        <div className="chat-scroll" id="chat-scroll">
          <div className="chat-inner">
            {!activeConversationId && messages.length === 0 && (
              <div className="welcome-panel">
                <div className="welcome-orbit"><div className="welcome-core"><Sparkles size={22} /></div><span className="orbit orbit-one" /><span className="orbit orbit-two" /><span className="orbit orbit-three" /></div>
                <p className="eyebrow">A CLEARER WAY THROUGH COMPLEX WORK</p>
                <h1>What are you<br /><span>working through?</span></h1>
                <p className="welcome-copy">Move from the first question to a working technical solution, with your projects and research in context.</p>
                <div className="mode-cards">
                  {MODE_INFO.map((item) => { const Icon = item.icon; return <button className={`mode-card ${mode === item.id ? "picked" : ""}`} key={item.id} onClick={() => setMode(item.id)}><span><Icon size={17} /></span><strong>{item.name}</strong><small>{item.summary}</small></button>; })}
                </div>
                <div className="starter-prompts"><span>TRY</span>
                  {catalog.native?.profile === "local-prototype"
                    ? <button onClick={() => { setMode("engineering"); setPrompt("An ice sample yields 32 counts/s, including a dark background of 5 counts/s. Report corrected rate."); }}>Correct a detector reading <ArrowUp size={12} /></button>
                    : mode === "engineering"
                    ? <button onClick={() => setPrompt("What is the voltage across a 4.7 kΩ resistor carrying 2 mA?")}>Calculate a voltage drop <ArrowUp size={12} /></button>
                    : <button onClick={() => setPrompt("Explain how a transformer uses self-attention, with a small diagram.")}>Explain self-attention <ArrowUp size={12} /></button>}
                  <button onClick={() => { setMode("architecture"); setPrompt("Design a reliable notification service for a multi-tenant SaaS product. Include a Mermaid diagram."); }}>Sketch a system design <ArrowUp size={12} /></button>
                  <button onClick={() => { setMode("research"); setPrompt("Find and compare recent public research on retrieval-augmented generation."); }}>Explore technical research <ArrowUp size={12} /></button>
                </div>
              </div>
            )}
            {isLoadingMessages && <div className="loading-thread"><LoaderCircle className="spin" size={18} /> Loading conversation…</div>}
            <div className="message-stack">
              {messages.map((message) => <MessageRow key={message.id} message={message} projectId={activeConversation?.project_id ?? null} streaming={isStreaming && message.id === streamMessageId} disabled={busy || isLoadingMessages} onRegenerate={() => void regenerate(message)} onResend={(content) => void resendEdited(message, content)} />)}
            </div>
            {streamError && <div className="stream-status" role="status"><span />{streamError}</div>}
            {authNotice && <div className="notice-banner"><span>{authNotice}</span><button onClick={() => setAuthNotice("")} aria-label="Dismiss"><X size={14} /></button></div>}
            <div className="bottom-space" />
          </div>
        </div>

        <div className="composer-area">
          {!catalog.configured && <div className="provider-callout"><Settings2 size={14} /><span>Research can quote project files and web sources. Engineering can calculate values for a DC resistor. Open-ended chat needs a configured model.</span></div>}
          {catalog.native && <div className="provider-callout"><Activity size={14} /><span>{catalog.native.notice}</span></div>}
          {user.share_new_messages && !activeProjectId && <label className="message-pool-choice">
            <input type="checkbox" checked={includeInPool} disabled={isStreaming} onChange={event => setIncludeInPool(event.target.checked)} />
            Include this message in the data pool for review
          </label>}
          <form className="composer" onSubmit={(event) => void sendMessage(event)}>
            <textarea ref={inputRef} value={prompt} onChange={(event) => setPrompt(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(); } }} placeholder={`Ask Medha ${currentMode.name.toLowerCase()}…`} rows={1} aria-label="Message Medha" />
            <div className="composer-bottom">
              <div className="composer-tools">
                <button className="tool-button" type="button" onClick={() => activeProjectId ? fileInput.current?.click() : setAuthNotice("Select or create a project before adding files.")} title={activeProjectId ? "Attach a project file" : "Choose a project before attaching files"}><FilePlus2 size={15} /><span>Attach</span></button>
                <input ref={fileInput} type="file" className="visually-hidden" accept={supportedFiles} onChange={(event) => void uploadFile(event)} />
                <label>Web sources <select aria-label="Web sources" value={searchMode} onChange={(event) => setSearchMode(event.target.value as typeof searchMode)}><option value="off">Off</option><option value="auto">Auto</option><option value="always">Always</option></select></label>
                <span className="composer-divider" />
                <select aria-label="Technical mode" value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
                  {MODE_INFO.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
                </select>
                <select aria-label="App building target" value={buildTarget} onChange={(event) => setBuildTarget(event.target.value as BuildTarget)}>
                  <option value="auto">App target: Auto</option><option value="apple">iPhone · iPad · Mac</option><option value="android">Android</option><option value="windows">Windows</option><option value="cross_platform">All platforms</option>
                </select>
                <select aria-label="AI model" value={modelName} onChange={(event) => setModelName(event.target.value)} disabled={catalog.models.length < 2}>
                  {!catalog.models.length && <option value="">No model configured</option>}
                  {catalog.models.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
                </select>
              </div>
              {isStreaming ? <button className="send-button stop-button" type="button" onClick={() => streamAbort.current?.abort()} aria-label="Stop generation"><X size={17} /></button> : <button className="send-button" type="submit" disabled={!prompt.trim()} aria-label="Send message"><ArrowUp size={18} /></button>}
            </div>
          </form>
          <div className="composer-footnote">AI-generated answers may be wrong.{searchMode !== "off" && <span> Public search receives your question when used.</span>}</div>
        </div>
      </section>

      {rightOpen && <aside className="context-panel" id="workspace-context">
        <div className="context-head"><div><span className="eyebrow">WORKSPACE CONTEXT</span><h2>{activeProject ? activeProject.name : "Project context"}</h2></div><button className="icon-button context-close" onClick={() => setRightOpen(false)} aria-label="Close context panel"><X size={16} /></button></div>
        <section className="context-section">
          <div className="context-section-head"><div><span>PROJECT FILES</span><small>{documents.length} saved</small></div><button className="small-icon-button" onClick={() => activeProjectId ? fileInput.current?.click() : setProjectDialog(true)} aria-label={activeProjectId ? "Add project file" : "Create a project to add files"}><Plus size={15} /></button></div>
          {!activeProject && <div className="context-empty"><FileCode2 size={18} /><p>Choose a project to keep files, conversations and instructions together.</p><button onClick={() => setProjectDialog(true)}>Create project</button></div>}
          {activeProject && documents.length === 0 && <div className="context-empty"><FileText size={18} /><p>Upload code or research files for Medha to use as project context.</p><button onClick={() => fileInput.current?.click()}>Add a file</button></div>}
          <div className="document-list">{documents.map((file) => <div className="document-row" key={file.id}><span className="file-type"><FileText size={15} /></span><span className="document-meta"><strong title={file.filename}>{file.filename}</strong><small>{shortSize(file.size_bytes)} · {file.chunk_count} passages</small></span><button onClick={() => void removeDocument(file.id)} className="small-icon-button" title={`Remove ${file.filename}`}><Trash2 size={14} /></button></div>)}</div>
        </section>
        <section className="context-section memory-section">
          <div className="context-section-head"><div><span>MEMORY</span><small>{memories.length} saved</small></div></div>
          <form className="memory-form" onSubmit={(event) => void addMemory(event)}><input value={memoryLabel} onChange={(event) => setMemoryLabel(event.target.value)} placeholder="Label" aria-label="Memory label" maxLength={120} /><textarea value={memoryDraft} onChange={(event) => setMemoryDraft(event.target.value)} placeholder="A preference or project fact to remember…" aria-label="Memory content" rows={3} maxLength={4000} /><button disabled={!memoryLabel.trim() || !memoryDraft.trim()}><Plus size={13} />Save memory</button></form>
          <div className="memory-list">{memories.filter((item) => !item.project_id || item.project_id === activeProjectId).slice(0, 5).map((item) => <div className="memory-row" key={item.id}><div><strong>{item.label}</strong><p>{item.content}</p></div><button className="small-icon-button" onClick={() => void deleteMemory(item.id)} aria-label={`Delete memory ${item.label}`}><X size={13} /></button></div>)}{!memories.length && <p className="context-footnote">Saved preferences stay under your control.</p>}</div>
        </section>
        {activeConversation && <section className="context-section reference-section"><div className="context-section-head"><div><span>REFERENCES</span><small>{messages.reduce((count, message) => count + message.sources.length, 0)} cited</small></div></div><div className="reference-list">{messages.flatMap((message) => message.sources).slice(-8).reverse().map((source, index) => <SourceCard key={`${source.url}-${index}`} source={source} compact />)}{!messages.some((message) => message.sources.length) && <p className="context-footnote">References from this conversation appear here.</p>}</div></section>}
        <div className="context-footer"><span className="privacy-mark"><span />PRIVATE WORKSPACE</span><span>Personal account</span></div>
      </aside>}

      {projectDialog && <div className="modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setProjectDialog(false); }}><section className="modal-card" role="dialog" aria-modal="true" aria-labelledby="project-dialog-title"><div className="modal-head"><div><span className="eyebrow">PROJECT WORKSPACE</span><h2 id="project-dialog-title">Create a project</h2></div><button className="icon-button" onClick={() => setProjectDialog(false)} aria-label="Close"><X size={17} /></button></div><form className="project-form" onSubmit={(event) => void createProject(event)}><label>Project name<input autoFocus value={projectName} onChange={(event) => setProjectName(event.target.value)} placeholder="e.g. Medha Development" maxLength={120} required /></label><label>Description<textarea value={projectDescription} onChange={(event) => setProjectDescription(event.target.value)} placeholder="What is this project about?" rows={3} maxLength={4000} /></label><label>Project instructions<textarea value={projectInstructions} onChange={(event) => setProjectInstructions(event.target.value)} placeholder="Tell Medha how to approach work in this project." rows={3} maxLength={8000} /></label><div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setProjectDialog(false)}>Cancel</button><button className="primary-button" disabled={!projectName.trim()}><Plus size={15} />Create project</button></div></form></section></div>}
    </main>
  );
}

function MessageRow({
  message,
  projectId,
  streaming,
  disabled,
  onRegenerate,
  onResend,
}: {
  message: Message;
  projectId: string | null;
  streaming: boolean;
  disabled: boolean;
  onRegenerate: () => void;
  onResend: (content: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      setCopied(false);
    }
  };

  return (
    <article className={`message-row ${isUser ? "from-user" : "from-assistant"}`}>
      <div className={`message-avatar ${isUser ? "user-avatar" : "assistant-avatar"}`}>{isUser ? "P" : <Sparkles size={15} />}</div>
      <div className="message-main">
        <div className="message-meta"><strong>{isUser ? "You" : "Medha"}</strong>{!isUser && message.model_name && <span>{message.model_name}</span>}<time>{formatDate(message.created_at)}</time>{streaming && <span className="live-label"><span />GENERATING</span>}</div>
        {editing ? <form className="edit-message-form" onSubmit={(event) => { event.preventDefault(); onResend(draft); setEditing(false); }}><textarea value={draft} onChange={(event) => setDraft(event.target.value)} rows={Math.min(10, Math.max(3, draft.split("\n").length))} /><div><button type="button" className="secondary-button" onClick={() => { setEditing(false); setDraft(message.content); }}>Cancel</button><button className="primary-button" disabled={!draft.trim()}><Send size={13} />Save & resend</button></div></form> : <div className={`message-content ${isUser ? "user-content" : "assistant-content"}`}>
          {message.content && message.model_provider === "extractive" ? <div style={{ whiteSpace: "pre-wrap" }}>{citationParts(message.content, message.id, message.sources).map((part, index) => part.href ? <a key={index} href={part.href}>{part.value}</a> : part.value)}</div>
            : message.content ? <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath, [remarkCitations, { messageId: message.id, sources: message.sources }]]} rehypePlugins={[rehypeHighlight, rehypeKatex]} components={MARKDOWN_COMPONENTS}>{message.content}</ReactMarkdown>
            : streaming ? <span className="typing-cursor" aria-label="Generating" /> : <span className="muted-response">No response was saved.</span>}
          {streaming && message.content && <span className="typing-cursor" />}
        </div>}
        {!isUser && message.sources?.length > 0 && <div className="source-grid">{message.sources.map((source, index) => <SourceCard key={`${source.url}-${index}`} source={source} messageId={message.id} />)}</div>}
        {!editing && <div className="message-actions">
          <button onClick={() => void copy()} title="Copy message">{copied ? <Check size={13} /> : <Copy size={13} />}<span>{copied ? "Copied" : "Copy"}</span></button>
          {message.role === "assistant" && !disabled && !message.id.startsWith("stream-") && <Link className="save-reply" href={`/library?reply=${encodeURIComponent(message.id)}${projectId ? "&project=" + encodeURIComponent(projectId) : ""}`}><Library size={13} />Save to library</Link>}
          {isUser && <button onClick={() => { setDraft(message.content); setEditing(true); }} disabled={disabled} title="Edit and resend"><Pencil size={13} /><span>Edit</span></button>}
          {!isUser && !streaming && <button onClick={onRegenerate} disabled={disabled} title="Regenerate response"><Activity size={13} /><span>Regenerate</span></button>}
        </div>}
      </div>
    </article>
  );
}

function SourceCard({ source, messageId, compact = false }: { source: Source; messageId?: string; compact?: boolean }) {
  const external = source.url.startsWith("https://") || source.url.startsWith("http://");
  const privateSource = source.url.startsWith("/api/projects/");
  const href = privateSource ? (source.reader_path?.startsWith("/papers/reader?") ? source.reader_path : `${apiBase}${source.url}`) : source.url;
  return <div id={messageId && source.n ? `source-${messageId}-${source.n}` : undefined} className={`source-card ${compact ? "compact" : ""}`}>
    <span className="source-kind">{source.n ? `[${source.n}] ` : ""}{source.kind || "REFERENCE"}</span>
    {external || privateSource ? <a href={href} target="_blank" rel="noopener noreferrer">{source.title}</a> : <strong>{source.title}</strong>}
    {(source.authors || source.year || source.published || source.venue) && <small>{[source.authors, source.published || source.year, source.venue].filter(Boolean).join(" · ")}</small>}
    {source.snippet && <p>{source.snippet}</p>}
    {source.attribution && <small>{source.attribution}</small>}
    {!compact && source.retrieved_at && <small>Retrieved {source.retrieved_at.slice(0, 10)}</small>}
  </div>;
}
