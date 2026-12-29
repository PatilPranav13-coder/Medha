"use client";

import {
  Activity,
  ArrowDown,
  ArrowUp,
  Upload,
  Atom,
  BookOpenText,
  MoreHorizontal,
  ArrowRight,
  PanelRight,
  SlidersHorizontal,
  ShieldCheck,
  ChevronRight,
  Code2,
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
  RefreshCw,
  ChevronDown,
  Pencil,
  Plus,
  Search,
  Send,
  Settings2,
  Sun,
  Trash2,
  Waypoints,
  X,
} from "lucide-react";
import Link from "next/link";
import { ChatActions, FindInChat } from "./chat-actions";
import { CodeBlock, CopyButton } from "./code-block";
import { Brand, Credentials, OrbitArt, Overlay, useVisibleHeight, useWorkspaceLayout } from "./workspace-ui";
import { MemoryDialog, MemoryPanel, type MemoryAction } from "./memory-panel";
import { ConversationContextPanel } from "./conversation-context";
import { chatSharing, conversationModel, conversationTitle, displayModelName, isMemoryCommand, isRecordId, promptContextLabel } from "@/lib/intelligence";
import { ProjectAttachment, UploadNotice, fileProblem, fileSize, type UploadState } from "./project-attachment";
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

import { withPassageHash } from "@/lib/passage-reader.mjs";
import { sourceExcerpts } from "@/lib/source-excerpts.mjs";
import { citationParts, remarkCitations } from "@/lib/citation-links.mjs";
import { catalogueLink, providerName, publicationDates, publicationKind } from "@/lib/source-provenance";

const MODE_INFO: { id: Mode; name: string; summary: string; icon: typeof Code2 }[] = [
  { id: "code", name: "Code", summary: "Write, debug and understand software.", icon: Code2 },
  { id: "research", name: "Research", summary: "Explore papers and technical sources.", icon: BookOpenText },
  { id: "architecture", name: "Architecture", summary: "Plan systems, APIs and diagrams.", icon: Layers3 },
  { id: "engineering", name: "Engineering", summary: "Explore circuits and physical models.", icon: Atom },
];

const MARKDOWN_COMPONENTS: Components = {
  a: ({ href, children }) => href?.startsWith("#source-") ? <a href={href}>{children}</a> : <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
  img: ({ alt }) => <span>{alt || "Image"}</span>,
  pre: CodeBlock,
};

function formatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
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
  // Linked and filtered chats can fall outside the recent page after refresh.
  const [openedChat, setOpenedChat] = useState<Conversation | null>(null);
  const activeConversationId = openedChat?.id ?? null;
  const [editingChat, setEditingChat] = useState<Conversation | null>(null);
  const [finding, setFinding] = useState(false);
  const findButton = useRef<HTMLButtonElement>(null);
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
  const [streamMessageId, setStreamMessageId] = useState<string | null>(null);
  const [streamError, setStreamError] = useState("");
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [searchText, setSearchText] = useState("");
  const [expandedHistory, setExpandedHistory] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const [historyPage, setHistoryPage] = useState(0);
  const [historyResult, setHistoryResult] = useState<{ key: string; items: Conversation[]; error: string } | null>(null);
  const [fileList, setFileList] = useState<{ projectId: string; rows: DocumentFile[] } | null>(null);
  const documents = fileList?.projectId === activeProjectId ? fileList.rows : [];
  const [fileRevision, setFileRevision] = useState(0);
  const [upload, setUpload] = useState<UploadState | null>(null);
  const visibleUpload = upload?.projectId === activeProjectId ? upload : null;
  const [attachment, setAttachment] = useState<{ file: File | null; multiple?: boolean } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [saving, setSaving] = useState(false);
  const busy = isStreaming || isPreparing || saving || upload?.status === "uploading";
  const [showLatest, setShowLatest] = useState(false);
  const threadRequest = useRef<AbortController | null>(null);
  const [memoryAction, setMemoryAction] = useState<MemoryAction | null>(null);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [projectDialog, setProjectDialog] = useState(false);
  const [projectName, setProjectName] = useState("");
  const [projectDescription, setProjectDescription] = useState("");
  const [projectInstructions, setProjectInstructions] = useState("");
  useVisibleHeight();
  const { layout, drawer, setDrawer } = useWorkspaceLayout();
  const [contextPinned, setContextPinned] = useState(true);
  const rightOpen = layout === "wide" ? contextPinned : drawer === "context";
  const closeDrawer = () => setDrawer(null);
  const toggleContext = () => {
    if (layout === "wide") setContextPinned(value => !value);
    else setDrawer(rightOpen ? null : "context");
  };
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [sidebarError, setSidebarError] = useState("");

  const streamAbort = useRef<AbortController | null>(null);
  const showProject = () => {
    if (busy || streamAbort.current || preparing.current) return;
    closeDrawer();
    setSidebarError("");
    setProjectDialog(true);
  };
  const fileInput = useRef<HTMLInputElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const chatRef = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);

  useEffect(() => {
    const chat = chatRef.current;
    if (!chat) return;
    if (!messages.length && !streamError) chat.scrollTop = 0;
    else if (followLatest.current || streamError) chat.scrollTop = chat.scrollHeight;
  }, [messages, streamError]);

  useEffect(() => {
    const view = chatRef.current;
    if (!view || !messages.length) return;
    // Keep the end of the answer visible as the keyboard opens or the
    // composer grows, unless the reader has scrolled back in the thread.
    const observer = new ResizeObserver(() => {
      if (followLatest.current) view.scrollTop = view.scrollHeight;
      setShowLatest(view.scrollHeight - view.scrollTop - view.clientHeight > 100);
    });
    observer.observe(view);
    return () => observer.disconnect();
  }, [messages.length]);

  const memoryCommand = isMemoryCommand(prompt);
  const sharing = chatSharing(prompt, searchMode, Boolean(user?.share_new_messages && !activeProjectId && includeInPool));
  const activeProject = projects.find((project) => project.id === activeProjectId) || null;
  const activeConversation = conversations.find(item => item.id === activeConversationId) ?? openedChat;
  const pageSize = 30;
  const term = searchText.trim();
  const historyKey = JSON.stringify([user?.id, activeProjectId, term, historyPage]);
  const isRecent = !term && !activeProjectId && historyPage === 0;
  const matchingHistory = historyResult?.key === historyKey ? historyResult : null;
  const historyItems = isRecent ? conversations : matchingHistory?.items || [];
  const abbreviated = !term && !historyPage && !expandedHistory;
  const visibleConversations = historyItems.slice(0, abbreviated ? 4 : pageSize);

  const focusSearch = useEffectEvent((event: KeyboardEvent) => {
    if (!user || event.isComposing || event.altKey || event.shiftKey || !(event.ctrlKey || event.metaKey)
        || event.key.toLowerCase() !== "k" || document.querySelector("dialog[open]:not(.overlay-left)")) return;
    event.preventDefault();
    if (layout === "compact") setDrawer("navigation");
    requestAnimationFrame(() => {
      searchRef.current?.focus();
      searchRef.current?.select();
    });
  });
  useEffect(() => {
    const handle = (event: KeyboardEvent) => focusSearch(event);
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, []);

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
      setFileList({ projectId: activeProjectId, rows: files });
      setMemories(memoryList);
    }).catch((error) => {
      if (active) setSidebarError(error instanceof Error ? error.message : "Could not load project context.");
    });
    return () => { active = false; };
  }, [activeProjectId, fileRevision]);

  // A conversation stays in its original project. Retain an unsent draft
  // when changing the destination, but never relabel the old transcript.
  const changeProject = (id: string | null) => {
    setFinding(false);
    threadRequest.current?.abort();
    setFileList(null);
    setFileRevision(version => version + 1);
    setIsLoadingMessages(false);
    setActiveProjectId(id);
    setOpenedChat(null);
    setMessages([]);
    setStreamError("");
    setSidebarError("");
    setHistoryPage(0);
    setSearchText("");
    setExpandedHistory(false);
    setUpload(null);
    setShowLatest(false);
    if (!id && prompt.trim()) setIncludeInPool(false);
    closeDrawer();
  };

  const openConversation = async (conversation: Conversation) => {
    if (busy || streamAbort.current || preparing.current) return;
    setFinding(false);
    threadRequest.current?.abort();
    const controller = new AbortController();
    threadRequest.current = controller;
    setMessages([]);
    setShowLatest(false);
    setUpload(null);
    setSearchText("");
    if (term) { setHistoryPage(0); setExpandedHistory(true); }
    followLatest.current = true;
    setOpenedChat(conversation);
    if (prompt.trim()) setIncludeInPool(false);
    if (activeProjectId !== conversation.project_id) {
      setFileList(null);
      setHistoryPage(0);
      setSidebarError("");
    }
    setActiveProjectId(conversation.project_id);
    setMode(conversation.mode);
    setModelName(conversationModel(conversation.model_name, catalog.models));
    closeDrawer();
    setStreamError("");
    setIsLoadingMessages(true);
    try {
      const rows = await api<Message[]>(`/api/conversations/${conversation.id}/messages`, { signal: controller.signal });
      if (!controller.signal.aborted) setMessages(rows);
    } catch (error) {
      if (!controller.signal.aborted) setStreamError(error instanceof Error ? error.message : "Could not load this conversation.");
    } finally {
      if (!controller.signal.aborted) setIsLoadingMessages(false);
    }
  };

  const openLinkedConversation = useEffectEvent(openConversation);
  useEffect(() => {
    if (!user || checkingSession) return;
    const id = new URLSearchParams(window.location.search).get("conversation");
    if (!isRecordId(id)) return;
    const controller = new AbortController();
    threadRequest.current = controller;
    // The linked conversation may be older than the first page of recent chats.
    api<Conversation>(`/api/conversations/${id}`, { signal: controller.signal })
      .then(item => { if (!controller.signal.aborted) return openLinkedConversation(item); })
      .catch(() => { if (!controller.signal.aborted) setSidebarError("This conversation is unavailable."); });
    return () => controller.abort();
  }, [checkingSession, user]);

  const startNewChat = () => {
    if (busy || streamAbort.current || preparing.current) return;
    setHistoryPage(0);
    setFinding(false);
    threadRequest.current?.abort();
    setIsLoadingMessages(false);
    setShowLatest(false);
    setUpload(null);
    setSearchText("");
    setIncludeInPool(true);
    setOpenedChat(null);
    setMessages([]);
    setMode("code");
    setPrompt("");
    setStreamError("");
    closeDrawer();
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
          if (event.model_provider === "memory") {
            // A refresh failure must not turn a successful save into a failed chat turn.
            void api<Memory[]>("/api/memories", { signal: controller.signal }).then(setMemories).catch(() => {
              if (!controller.signal.aborted) setSidebarError("Could not refresh memories. Refresh the workspace to try again.");
            });
          }
          const sources = Array.isArray(event.sources) ? event.sources as Source[] : [];
          setMessages((current) => current.map((message) => message.id === temporaryId ? {
            ...message, sources, model_name: String(event.model || modelName), model_provider: String(event.model_provider || ""),
            summary_used: event.summary_used === true,
            memory_count: typeof event.memory_count === "number" ? event.memory_count : 0,
          } : message));
        },
        onError: (message) => {
          setStreamMessageId(null);
          setStreamError(message);
          setMessages((current) => current.map((item) => item.id === temporaryId ? { ...item, content: item.content || `Nivaru could not finish: ${message}` } : item));
        },
      }, controller.signal);
    } catch (error) {
      if (controller.signal.aborted) {
        setStreamError("Generation stopped.");
      } else {
        const message = error instanceof Error ? error.message : "The model request failed.";
        setStreamError(message);
        setMessages((current) => current.map((item) => item.id === temporaryId ? { ...item, content: item.content || `Nivaru is not ready: ${message}` } : item));
      }
    } finally {
      // Keep navigation locked until the confirmed transcript is installed.
      // Use a fresh request even when the generation controller was aborted.
      setStreamMessageId(null);
      const [history, list] = await Promise.allSettled([
        api<Message[]>(`/api/conversations/${conversationId}/messages`),
        api<Conversation[]>("/api/conversations"),
      ]);
      if (history.status === "fulfilled") setMessages(history.value);
      else setStreamError(current => current || "Could not check saved messages. Reopen this conversation to verify the reply.");
      if (list.status === "fulfilled") {
        const saved = list.value.find(item => item.id === conversationId);
        if (saved) setOpenedChat(current => current?.id === saved.id ? saved : current);
        setConversations(list.value);
      } else setSidebarError("Could not refresh the conversation list.");
      streamAbort.current = null;
      setIsStreaming(false);
      if (window.matchMedia("(pointer: fine)").matches) inputRef.current?.focus();
    }
  };

  const sendMessage = async (event?: FormEvent) => {
    event?.preventDefault();
    const content = prompt.trim();
    if (!content || busy || streamAbort.current || preparing.current || isLoadingMessages) return;
    // State updates alone cannot exclude two submissions in one React turn.
    preparing.current = true;
    threadRequest.current?.abort();
    setIsPreparing(true);
    setFinding(false);
    followLatest.current = true;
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
        setOpenedChat(conversation);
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
        content, mode, model_name: modelName || null, build_target: buildTarget, ...sharing,
      }, conversationId, assistantId);
      if (!memoryCommand) setIncludeInPool(true);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not create the conversation.";
      setStreamError(message);
      setPrompt(current => current || content);
    } finally {
      preparing.current = false;
      setIsPreparing(false);
    }
  };

  const regenerate = async (message: Message) => {
    if (!activeConversationId || busy || streamAbort.current || preparing.current || isLoadingMessages) return;
    setMessages((current) => current.map((item) => item.id === message.id ? { ...item, content: "", sources: [], summary_used: false, memory_count: 0 } : item));
    setFinding(false);
    await runStream(`/api/conversations/${activeConversationId}/messages/${message.id}/regenerate`, { search_mode: searchMode }, activeConversationId, message.id);
  };

  const resendEdited = async (message: Message, content: string) => {
    if (!activeConversationId || busy || streamAbort.current || preparing.current || isLoadingMessages) return;
    preparing.current = true;
    setIsPreparing(true);
    setFinding(false);
    try {
      await api<Message>(`/api/conversations/${activeConversationId}/messages/${message.id}`, { method: "PATCH", body: JSON.stringify({ content }) });
      setMessages((current) => current.map((item) => item.id === message.id ? { ...item, content } : item));
      const assistantId = `stream-${crypto.randomUUID()}`;
      setMessages((current) => [...current.filter((item) => item.created_at <= message.created_at), { id: assistantId, role: "assistant", content: "", model_name: modelName, input_tokens: null, output_tokens: null, sources: [], created_at: new Date().toISOString() }]);
      await runStream(`/api/conversations/${activeConversationId}/messages/${message.id}/resend`, { search_mode: isMemoryCommand(content) ? "off" : searchMode, model_name: modelName || null, mode, build_target: buildTarget }, activeConversationId, assistantId);
    } catch (error) {
      setStreamError(error instanceof Error ? error.message : "Could not resend the edited message.");
    } finally {
      preparing.current = false;
      setIsPreparing(false);
    }
  };

  const closeProject = () => { if (!saving) setProjectDialog(false); };

  const createProject = async (event: FormEvent) => {
    event.preventDefault();
    if (!projectName.trim() || busy) return;
    setSaving(true);
    try {
      const project = await api<Project>("/api/projects", {
        method: "POST",
        body: JSON.stringify({ name: projectName.trim(), description: projectDescription, instructions: projectInstructions }),
      });
      setProjects((current) => [project, ...current]);
      changeProject(project.id);
      setProjectDialog(false);
      setProjectName("");
      setProjectDescription("");
      setProjectInstructions("");
      setSidebarError("");
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not create the project.");
    } finally {
      setSaving(false);
    }
  };

  const uploadFile = async (target: Project, file: File, created = false) => {
    if (busy) return;
    if (created) setProjects(current => [target, ...current]);
    if (target.id !== activeProjectId) changeProject(target.id);
    setAttachment(null);
    setSidebarError("");
    const scope = { projectId: target.id, filename: file.name };
    const problem = fileProblem(file);
    if (problem) {
      setUpload({ ...scope, status: "failed", message: problem });
      return;
    }
    setUpload({ ...scope, status: "uploading" });
    const formData = new FormData();
    formData.set("file", file);
    try {
      const saved = await api<DocumentFile>(`/api/projects/${target.id}/documents`, { method: "POST", body: formData });
      setUpload({ ...scope, status: "saved", documentId: saved.id });
      setFileRevision(version => version + 1);
    } catch (error) {
      setUpload({ ...scope, status: "failed", message: error instanceof Error ? error.message : "File upload failed." });
    }
  };

  const attach = () => {
    if (busy) return;
    if (activeProject) fileInput.current?.click();
    else {
      closeDrawer();
      setAttachment({ file: null });
    }
  };

  const removeDocument = async (documentId: string) => {
    if (!activeProjectId || busy) return;
    const file = documents.find(item => item.id === documentId);
    if (!file || !window.confirm(`Delete “${file.filename}” from this project and its library?`)) return;
    setSaving(true);
    try {
      await api(`/api/projects/${activeProjectId}/documents/${documentId}`, { method: "DELETE" });
      setFileRevision(version => version + 1);
      if (visibleUpload?.status === "saved" && visibleUpload.documentId === documentId) setUpload(null);
    } catch (error) {
      setSidebarError(error instanceof Error ? error.message : "Could not delete this file.");
    } finally {
      setSaving(false);
    }
  };

  function renamedChat(updated: Conversation) {
    // The server orders the history by last change. Also update filtered
    // results through their existing fetch when a title stops matching.
    if (updated.id === activeConversationId) setOpenedChat(updated);
    setConversations(current => [updated, ...current.filter(chat => chat.id !== updated.id)]);
    setHistoryResult(null);
    setHistoryPage(0);
  }

  function deletedChat(id: string) {
    setConversations(current => current.filter(chat => chat.id !== id));
    setHistoryResult(null);
    if (historyPage && historyItems.length === 1) setHistoryPage(page => page - 1);
    if (id !== activeConversationId) return;
    // Deleting a stored transcript must not discard the unsent composer.
    threadRequest.current?.abort();
    setOpenedChat(null);
    setIsLoadingMessages(false);
    setMessages([]);
    setStreamError("");
    setFinding(false);
    setShowLatest(false);
    const location = new URL(window.location.href);
    if (location.searchParams.get("conversation") === id) {
      location.searchParams.delete("conversation");
      window.history.replaceState(null, "", location);
    }
  }

  function closeFind() {
    setFinding(false);
    requestAnimationFrame(() => findButton.current?.focus());
  }

  const logout = async () => {
    if (busy || streamAbort.current || preparing.current) return;
    threadRequest.current?.abort();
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

  if (checkingSession) return <div className="boot-screen"><Brand /><LoaderCircle className="spin" size={18} /></div>;

  if (!user) {
    return (
      <main className="signin-page">
        <div className="signin-art">
          <Brand />
          <OrbitArt />
          <div className="signin-caption">Research<span />Code<span />Engineering</div>
        </div>
        <div className="signin-body">
        <section className="signin-card">
          <h1>{authMode === "register" ? "Create your Free account" : "Welcome back"}</h1>
          <p className="auth-copy">{authMode === "register" ? "Set up your personal workspace." : "Sign in to your Nivaru workspace."}</p>
          <form className="auth-form" onSubmit={submitAuth}>
            <Credentials key={authMode} registering={authMode === "register"} email={authEmail} password={authPassword}
              setEmail={setAuthEmail} setPassword={setAuthPassword} />
            {authMode === "register" && <span className="field-hint">Use at least 10 characters.</span>}
            {authMode === "register" && <fieldset className="signup-consent">
              <legend>How Nivaru uses your data</legend>
              <p>{notice?.notice ?? "Loading signup notice…"}</p>
              <label><input type="checkbox" checked={consent} disabled={!notice} required onChange={event => setConsent(event.target.checked)} />I agree to this use of my data.</label>
            </fieldset>}
            {authError && <div className="inline-error" role="alert">{authError}</div>}
            <button className="primary-button auth-submit" disabled={authBusy || (authMode === "register" && (!notice || !consent))}>{authBusy ? <LoaderCircle size={16} className="spin" /> : null}{authMode === "register" ? "Start on Free" : "Sign in"}<ArrowRight size={18} /></button>
          </form>
          <p className="auth-switch">{authMode === "register" ? "Already have an account?" : "New to Nivaru?"} <button disabled={authBusy} onClick={() => void switchAuth()}>{authMode === "register" ? "Sign in" : "Create a Free account"}</button></p>
          <div className="auth-security"><ShieldCheck size={16} /> Personal projects are private to your account.</div>
        </section>
        </div>
      </main>
    );
  }

  const currentMode = MODE_INFO.find((item) => item.id === mode) || MODE_INFO[0];
  const ModeIcon = currentMode.icon;
  const initial = Array.from(user.display_name.trim() || user.email)[0]?.toUpperCase() || "U";
  const navigation = (
      <aside className="sidebar">
        <div className="sidebar-head">
          <button className="wordmark" disabled={busy} onClick={startNewChat} aria-label="Nivaru home"><Brand /></button>
          <button className="icon-button sidebar-close" onClick={closeDrawer} aria-label="Close sidebar"><X size={17} /></button>
        </div>
        <button className="new-chat-button" disabled={busy} onClick={startNewChat}><Plus size={16} /><span>New conversation</span></button>
        <div className="sidebar-search">
          <Search size={16} />
          <input type="search" ref={searchRef} value={searchText} maxLength={160}
            onChange={event => { setHistoryPage(0); setSearchText(event.target.value); }}
            onKeyDown={event => {
              if (event.key === "Escape" && searchText) {
                event.preventDefault();
                setSearchText("");
                setHistoryPage(0);
              }
            }}
            placeholder="Search chats" aria-label="Search conversations" aria-keyshortcuts="Control+k Meta+k" />
          {searchText ? <button type="button" aria-label="Clear search" onClick={() => {
            setSearchText(""); setHistoryPage(0); searchRef.current?.focus();
          }}><X size={15} /></button> : <kbd aria-hidden="true">Ctrl / ⌘ K</kbd>}
        </div>
        <div className="sidebar-scroll" key={term ? "results" : "browse"}>
        {!term && <>
        <div className="sidebar-section-head projects-head"><span>PROJECTS</span><button disabled={busy} onClick={showProject} aria-label="Create project"><Plus size={15} /></button></div>
        <div className="project-list">
          <button className={`project-row ${activeProjectId === null ? "selected" : ""}`} disabled={busy} onClick={() => changeProject(null)}><FolderKanban size={15} /><span>All conversations</span></button>
          {projects.map((project) => <button key={project.id} className={`project-row ${activeProjectId === project.id ? "selected" : ""}`} disabled={busy} onClick={() => changeProject(project.id)}><span className="project-dot" /> <span>{project.name}</span><span className="project-count">{conversations.filter((item) => item.project_id === project.id).length}</span></button>)}
        </div>
        </>}
        <div className="sidebar-section-head recent-head"><span>{term ? "SEARCH RESULTS" : "RECENT"}</span><button aria-label="Refresh conversations" onClick={() => refreshWorkspace()}><RefreshCw size={14} /></button></div>
        <div className="conversation-list">
          {visibleConversations.map((conversation) => <div className={`conversation-row ${activeConversationId === conversation.id ? "selected" : ""}`} key={conversation.id}>
            <button disabled={busy} onClick={() => void openConversation(conversation)} title={conversationTitle(conversation.title)}
              aria-current={activeConversationId === conversation.id ? "page" : undefined}>
              <MessageSquareText size={14} /><span>{conversationTitle(conversation.title)}</span>
            </button>
            <button className="row-actions" disabled={busy} aria-label={`Manage chat ${conversationTitle(conversation.title)}`}
              title="Rename or delete chat" aria-haspopup="dialog" onClick={() => setEditingChat(conversation)}>
              <MoreHorizontal size={17} />
            </button>
          </div>)}
          {!visibleConversations.length && <p role="status" className="sidebar-empty">{(!isRecent && !matchingHistory) ? "Searching history…" : matchingHistory?.error || (term ? "No conversations match your search." : "No saved conversations on this page.")}</p>}
          {!term && !historyPage && historyItems.length > 4 &&
            <button className="history-expand" aria-expanded={expandedHistory} onClick={() => setExpandedHistory(value => !value)}>
              <ChevronDown size={15} />{expandedHistory ? "Show fewer chats" : "Show more chats"}
            </button>}
          {!abbreviated && (historyPage > 0 || historyItems.length > pageSize) && <div className="history-pager">
            <button type="button" disabled={historyPage === 0} onClick={() => setHistoryPage(page => page - 1)}>Previous</button>
            <span>Page {historyPage + 1}</span>
            <button type="button" disabled={historyItems.length <= pageSize} onClick={() => setHistoryPage(page => page + 1)}>Next</button>
          </div>}
        </div>
        {!term && <>
        <div className="sidebar-section-head"><span>TOOLS</span></div>
        <Link href={activeProjectId ? `/intelligence?project=${encodeURIComponent(activeProjectId)}` : "/intelligence"} className="mode-nav-item"><Waypoints size={16} /><span>Nivaru Intelligence</span></Link>
        <Link href="/papers" className="mode-nav-item"><BookOpenText size={16} /><span>Paper Finder</span></Link>
        <Link href="/lab" className="mode-nav-item"><Atom size={16} /><span>Computational Lab</span></Link>
        <Link href={activeProjectId ? `/library?project=${activeProjectId}` : "/library"} className="mode-nav-item"><Library size={16} /><span>Project library</span></Link>
        <Link href={activeProjectId ? `/factory?project=${encodeURIComponent(activeProjectId)}` : "/factory"} className="mode-nav-item"><GitBranch size={16} /><span>App Developer</span></Link>
        <Link href="/studio" className="mode-nav-item"><Code2 size={16} /><span>Studio</span></Link>
        <Link href="/models" className="mode-nav-item"><Activity size={16} /><span>Model Lab & activity</span></Link>
        {catalog.gateway?.enabled && <Link href="/agent" className="mode-nav-item"><Activity size={16} /><span>Agent runs</span></Link>}
        <div className="sidebar-section-head"><span>MODES</span></div>
        <nav className="mode-nav" aria-label="Technical modes">
          {MODE_INFO.map((item) => {
            const Icon = item.icon;
            return <button key={item.id} className={`mode-nav-item ${mode === item.id ? "active" : ""}`} aria-pressed={mode === item.id} onClick={() => { setMode(item.id); closeDrawer(); }}><Icon size={16} /><span>{item.name}</span>{mode === item.id && <span className="nav-current" />}</button>;
          })}
        </nav>
        </>}
        {sidebarError && <p className="sidebar-error" role="status">{sidebarError}</p>}
        </div>
        <div className="sidebar-footer">
          <Link className="account-identity" href="/settings" aria-label="Account settings"><span className="profile-avatar">{initial}</span><span className="profile-details"><strong>{user.display_name || user.email.split("@")[0]}</strong><small>{user.email}</small></span><ChevronRight size={14} /></Link>
          <div className="footer-tools">
            <Link className="profile-row" href="/workspaces" aria-label="Manage workspace memberships"><small>{user.plan === "free" ? "Free" : user.plan}</small>Workspaces</Link>
            <Link className="icon-button" title="Account settings" aria-label="Open settings" href="/settings"><Settings2 size={16} /></Link>
            <button className="icon-button" title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"} onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}</button>
            <button className="icon-button" title="Sign out" disabled={busy} onClick={() => void logout()}><LogOut size={16} /></button>
          </div>
        </div>
      </aside>
  );
  const context = (
      <aside className="context-panel" id="workspace-context">
        <div className="context-head"><div><span className="eyebrow">{activeProject ? "CURRENT PROJECT" : "WORKSPACE"}</span><h2>{activeProject ? activeProject.name : "Project context"}</h2></div><button className="icon-button context-close" onClick={toggleContext} aria-label="Close context panel"><X size={16} /></button></div>
        {sidebarError && <p role="alert" className="inline-error">{sidebarError}</p>}
        {activeConversation && <ConversationContextPanel key={activeConversation.id}
          conversation={activeConversation} busy={isLoadingMessages || busy} fileCount={documents.length}
          onShowCitation={(event) => {
            if (layout === "wide" || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            const target = document.getElementById(event.currentTarget.hash.slice(1));
            if (!target) return;
            // The transcript is inert while the native dialog is open.
            event.preventDefault();
            closeDrawer();
            window.requestAnimationFrame(() => {
              target.scrollIntoView({ block: "center" });
              target.focus({ preventScroll: true });
            });
          }} />}
        <section className="context-section">
          <div className="context-section-head"><div><span>PROJECT FILES</span><small>{documents.length} saved</small></div><button className="small-icon-button" onClick={attach} disabled={busy} aria-label="Add project file"><Plus size={15} /></button></div>
          {!activeProject && <div className="context-empty">
            <FileCode2 size={20} /><p>Keep files and conversations together in a project.</p>
            <div className="context-file-actions">
              <button disabled={busy} onClick={attach}><FilePlus2 size={14} />Add a file</button>
              <button disabled={busy} onClick={showProject}>Create project</button>
            </div>
          </div>}
          {activeProject && documents.length === 0 && <div className="context-empty"><FileText size={18} /><p>Upload code or research files for Nivaru to use as project context.</p><button disabled={busy} onClick={attach}>Add a file</button></div>}
          {drawer === "context" && visibleUpload && <UploadNotice upload={visibleUpload} dismiss={() => setUpload(null)} />}
          <div className="document-list">{documents.map((file) => <div className="document-row" key={file.id}><span className="file-type"><FileText size={15} /></span><span className="document-meta"><strong title={file.filename}>{file.filename}</strong><small>{fileSize(file.size_bytes)} · {file.chunk_count} passages</small></span><button disabled={busy} onClick={() => void removeDocument(file.id)} className="small-icon-button" title={`Remove ${file.filename}`}><Trash2 size={14} /></button></div>)}</div>
        </section>
        {activeProject && <Link className="project-library-link" href={`/library?project=${activeProject.id}`}>
          <Library size={16} />Open project library<ArrowRight size={14} />
        </Link>}
        <MemoryPanel key={activeProjectId ?? "global"} project={activeProjectId} memories={memories} open={setMemoryAction} />
        {activeConversation && <section className="context-section reference-section"><div className="context-section-head"><div><span>REFERENCES</span><small>{messages.reduce((count, message) => count + message.sources.length, 0)} cited</small></div></div><div className="reference-list">{messages.flatMap((message) => message.sources).slice(-8).reverse().map((source, index) => <SourceCard key={`${source.url}-${index}`} source={source} compact />)}{!messages.some((message) => message.sources.length) && <p className="context-footnote">References from this conversation appear here.</p>}</div></section>}
        <div className="context-footer"><span className="privacy-mark"><span />PRIVATE WORKSPACE</span><span>Personal account</span></div>
      </aside>
  );

  return (
    <main className="workspace-shell" data-layout={layout}>
      {layout !== "compact" ? navigation : drawer === "navigation" &&
        <Overlay name="Navigation" side="left" close={closeDrawer}>{navigation}</Overlay>}

      <section className="center-column"
        onDragOver={event => {
          if (!event.dataTransfer.types.includes("Files")) return;
          event.preventDefault();
          event.dataTransfer.dropEffect = busy ? "none" : "copy";
          if (!busy) setDragging(true);
        }}
        onDragLeave={event => {
          if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false);
        }}
        onDrop={event => {
          if (!event.dataTransfer.types.includes("Files")) return;
          event.preventDefault();
          setDragging(false);
          if (!busy) setAttachment({
            file: event.dataTransfer.files.length === 1 ? event.dataTransfer.files[0] : null,
            multiple: event.dataTransfer.files.length > 1,
          });
        }}>
        {dragging && <div className="chat-drop"><Upload size={32} />Drop a file to review before uploading</div>}
        <header className="topbar">
          {finding && activeConversation ? (
            <FindInChat thread={chatRef} close={closeFind} />
          ) : <>
            <div className="topbar-left">
              <button className="icon-button mobile-menu" aria-haspopup="dialog" aria-expanded={drawer === "navigation"}
                onClick={() => setDrawer("navigation")} aria-label="Open navigation"><Menu size={18} /></button>
              <div className="mode-heading">
                <span className={`mode-icon mode-${mode}`}><ModeIcon size={15} /></span>
                {activeConversation ?
                  <button className="thread-title" disabled={busy} aria-haspopup="dialog" aria-label={`Manage current chat ${conversationTitle(activeConversation.title)}`}
                    title={conversationTitle(activeConversation.title)} onClick={() => setEditingChat(activeConversation)}>
                    <span className="mode-title"><span>{conversationTitle(activeConversation.title)}</span><ChevronDown size={14} /></span>
                    <span className="mode-subtitle project-name">{currentMode.name} · {activeProject?.name || "Personal chat"}</span>
                  </button> :
                  <div>
                    <div className="mode-title">Nivaru {currentMode.name}</div>
                    <div className={activeProject ? "mode-subtitle project-name" : "mode-subtitle"}>
                      {activeProject ? activeProject.name : "Technical intelligence workspace"}
                    </div>
                  </div>}
              </div>
            </div>
            <div className="topbar-right">
              <span className={`provider-indicator ${catalog.configured ? "ready" : ""}`}
                title={catalog.configured ? `Configured provider: ${catalog.provider}; availability is checked when used` : "Configure an AI provider on the server"}>
                <span />{catalog.configured ? catalog.provider : "Model setup needed"}
              </span>
              {activeConversation && messages.length > 0 &&
                <button ref={findButton} className="icon-button" disabled={busy} onClick={() => setFinding(true)}
                  aria-label="Find in chat" title="Find in chat"><Search size={18} /></button>}
              <button className="icon-button" onClick={toggleContext} title={rightOpen ? "Hide context panel" : "Show context panel"}
                aria-label="Toggle context panel" aria-expanded={rightOpen} aria-controls={rightOpen ? "workspace-context" : undefined}>
                <PanelRight size={19} />
              </button>
            </div>
          </>}
        </header>

        <div className="chat-scroll" id="chat-scroll" ref={chatRef} onScroll={event => {
          const view = event.currentTarget;
          const remaining = view.scrollHeight - view.scrollTop - view.clientHeight;
          followLatest.current = remaining < 48;
          setShowLatest(remaining > 100);
        }}>
          <div className="chat-inner">
            {!activeConversationId && messages.length === 0 && (
              <div className="welcome-panel">
                <Brand iconOnly />
                <h1>What are you working on?</h1>
                <div className="mode-cards">
                  {MODE_INFO.map((item) => { const Icon = item.icon; return <button className={`mode-card ${mode === item.id ? "picked" : ""}`} key={item.id} aria-pressed={mode === item.id} onClick={() => setMode(item.id)}><span><Icon size={20} /></span><strong>{item.name}</strong><small>{item.summary}</small></button>; })}
                </div>
                <div className="starter-prompts"><span>Try a prompt</span>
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
              {messages.map((message) => <MessageRow key={message.id} message={message} initial={initial} projectId={activeConversation?.project_id ?? null} streaming={isStreaming && message.id === streamMessageId} disabled={busy || isLoadingMessages} onRegenerate={() => void regenerate(message)} onResend={(content) => void resendEdited(message, content)} />)}
            </div>
            {streamError && <div className="stream-status" role="status"><span />{streamError}</div>}
            <div className="bottom-space" />
            {!memoryCommand && !catalog.configured && <div className="provider-callout"><Settings2 size={14} /><span>Open-ended chat needs a model. You can still search project files or calculate a resistor’s voltage drop.</span></div>}
            {!memoryCommand && catalog.native && <div className="provider-callout"><Activity size={14} /><span>{catalog.native.notice}</span></div>}
          </div>
        </div>

        {showLatest && messages.length > 0 && <div className="jump-row">
          <button className="jump-latest" onClick={() => {
            const chat = chatRef.current;
            if (chat) chat.scrollTop = chat.scrollHeight;
            followLatest.current = true;
            setShowLatest(false);
          }}><ArrowDown size={15} />Latest message</button>
        </div>}
        <div className="composer-area">
          {drawer !== "context" && visibleUpload && <UploadNotice upload={visibleUpload} dismiss={() => setUpload(null)} />}
          {memoryCommand && <div className="provider-callout" id="memory-notice" role="status" style={{ color: "var(--text-soft)", fontSize: "12px" }}>
            Nivaru saves accepted memories locally and keeps the chat transcript separately. Web search and data pool sharing are off.
            If enabled, semantic indexing sends the saved fact to the embedding service.
          </div>}
          {user.share_new_messages && !activeProjectId && !memoryCommand && <label className="message-pool-choice">
            <input type="checkbox" checked={includeInPool} disabled={busy} onChange={event => setIncludeInPool(event.target.checked)} />
            Include this message in the data pool for review
          </label>}
          <form className="composer" onSubmit={(event) => void sendMessage(event)}>
            <textarea ref={inputRef} value={prompt} onChange={(event) => setPrompt(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing && !window.matchMedia("(pointer: coarse)").matches) { event.preventDefault(); void sendMessage(); } }} placeholder={`Ask Nivaru ${currentMode.name.toLowerCase()}…`} rows={1} aria-label="Message Nivaru" aria-describedby={memoryCommand ? "memory-notice" : undefined} />
            <div className="composer-bottom">
              <div className="composer-tools">
                <button className="tool-button" type="button" aria-label="Attach a project file" disabled={busy} onClick={attach} title={activeProject ? `Upload to ${activeProject.name}` : "Choose a project and file"}><FilePlus2 size={18} /><span>Attach</span></button>
                <input ref={fileInput} type="file" tabIndex={-1} aria-label="Project file" className="visually-hidden" accept={supportedFiles}
                  onChange={event => {
                    const file = event.target.files?.[0];
                    event.target.value = "";
                    if (file && activeProject) void uploadFile(activeProject, file);
                  }} />
                <span className="composer-divider" />
                <select aria-label="Technical mode" value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
                  {MODE_INFO.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
                </select>
                <button className="tool-button chat-settings" type="button" onClick={() => setDrawer("options")}
                  aria-label="Chat settings" aria-haspopup="dialog" aria-expanded={drawer === "options"} title="Web sources, app target and model">
                  <SlidersHorizontal size={17} /><span>Settings</span>
                  {sharing.search_mode !== "off" && <i aria-label="Web enabled" />}
                </button>
              </div>
              {isStreaming && !streamMessageId ? (
                <button className="send-button" type="button" disabled aria-label="Checking saved conversation">…</button>
              ) : isStreaming ? <button className="send-button stop-button" type="button" onClick={() => streamAbort.current?.abort()} aria-label="Stop generation"><X size={17} /></button> : <button className="send-button" type="submit" disabled={!prompt.trim() || busy || isLoadingMessages} aria-label="Send message"><ArrowUp size={18} /></button>}
            </div>
          </form>
          <div className="composer-footnote">AI-generated answers may be wrong.{sharing.search_mode !== "off" && <span> Public search receives your question when used.</span>}</div>
        </div>
      </section>

      {rightOpen && (layout === "wide" ? context :
        <Overlay name="Project context" side="right" close={closeDrawer}>{context}</Overlay>)}

      {drawer === "options" && <Overlay name="Chat settings" side="center" close={closeDrawer}>
        <section className="modal-card">
          <div className="modal-head"><h2>Chat settings</h2><button className="icon-button" onClick={closeDrawer} aria-label="Close chat settings"><X size={18} /></button></div>
          <div className="chat-options">
            <label>Web sources <select aria-label="Web sources" value={sharing.search_mode} disabled={memoryCommand} onChange={(event) => setSearchMode(event.target.value as typeof searchMode)}><option value="off">Off</option><option value="auto">Auto</option><option value="always">Always</option></select></label>
            <label>App building target<select aria-label="App building target" value={buildTarget} onChange={(event) => setBuildTarget(event.target.value as BuildTarget)}>
                  <option value="auto">App target: Auto</option><option value="apple">iPhone · iPad · Mac</option><option value="android">Android</option><option value="windows">Windows</option><option value="cross_platform">All platforms</option>
                </select></label>
                <label>AI model<select aria-label="AI model" value={modelName} onChange={(event) => setModelName(event.target.value)} disabled={catalog.models.length < 2}>
                  {!catalog.models.length && <option value="">No model configured</option>}
                  {catalog.models.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
                </select></label>
            <p>When web search is used, public search receives your question.</p>
            <button type="button" className="primary-button" onClick={closeDrawer}>Done</button>
          </div>
        </section>
      </Overlay>}
      {memoryAction && <MemoryDialog action={memoryAction} update={setMemories} close={() => setMemoryAction(null)} />}
      {editingChat && <ChatActions chat={{ ...editingChat, title: conversationTitle(editingChat.title) }} projectName={projects.find(project => project.id === editingChat.project_id)?.name}
        close={() => setEditingChat(null)} onRename={renamedChat} onDelete={() => deletedChat(editingChat.id)} />}
      {attachment && <ProjectAttachment projects={projects} project={activeProject} initialFile={attachment.file} multiple={attachment.multiple}
        hasConversation={!!activeConversationId} onSave={uploadFile} close={() => setAttachment(null)} />}
      {projectDialog && <Overlay name="Create a project" side="center" close={closeProject}><section className="modal-card"><div className="modal-head"><div><span className="eyebrow">PROJECT WORKSPACE</span><h2 id="project-dialog-title">Create a project</h2></div><button className="icon-button" disabled={saving} onClick={closeProject} aria-label="Close"><X size={17} /></button></div><form className="project-form" onSubmit={(event) => void createProject(event)}><label>Project name<input autoFocus value={projectName} onChange={(event) => setProjectName(event.target.value)} placeholder="e.g. Nivaru Development" maxLength={120} required /></label><label>Description<textarea value={projectDescription} onChange={(event) => setProjectDescription(event.target.value)} placeholder="What is this project about?" rows={3} maxLength={4000} /></label><label>Project instructions<textarea value={projectInstructions} onChange={(event) => setProjectInstructions(event.target.value)} placeholder="Tell Nivaru how to approach work in this project." rows={3} maxLength={8000} /></label>{sidebarError && <p className="inline-error" role="alert">{sidebarError}</p>}<div className="modal-actions"><button type="button" className="secondary-button" disabled={saving} onClick={closeProject}>Cancel</button><button className="primary-button" disabled={busy || !projectName.trim()}><Plus size={15} />Create project</button></div></form></section></Overlay>}
    </main>
  );
}

function MessageRow({
  message,
  initial,
  projectId,
  streaming,
  disabled,
  onRegenerate,
  onResend,
}: {
  message: Message;
  initial: string;
  projectId: string | null;
  streaming: boolean;
  disabled: boolean;
  onRegenerate: () => void;
  onResend: (content: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);
  const isUser = message.role === "user";
  const promptContext = promptContextLabel(message, streaming);

  return (
    <article className={`message-row ${isUser ? "from-user" : "from-assistant"}`}>
      <div aria-hidden="true" className={`message-avatar ${isUser ? "user-avatar" : "assistant-avatar"}`}>{isUser ? initial : <Brand iconOnly />}</div>
      <div className="message-main">
        <div className="message-meta"><strong>{isUser ? "You" : "Nivaru"}</strong>{!isUser && message.model_name && <span title={message.model_name}>{displayModelName(message.model_name, message.model_provider)}</span>}<time>{formatDate(message.created_at)}</time>{streaming && <span className="live-label"><span />GENERATING</span>}</div>
        {editing ? <form className="edit-message-form" onSubmit={(event) => { event.preventDefault(); onResend(draft); setEditing(false); }}><textarea value={draft} onChange={(event) => setDraft(event.target.value)} rows={Math.min(10, Math.max(3, draft.split("\n").length))} /><div><button type="button" className="secondary-button" onClick={() => { setEditing(false); setDraft(message.content); }}>Cancel</button><button className="primary-button" disabled={!draft.trim()}><Send size={13} />Save & resend</button></div></form> : <div className={`message-content ${isUser ? "user-content" : "assistant-content"}`}>
          {message.content && (message.model_provider === "extractive" || message.sources?.some(source => source.evidence_spans?.length)) ? <div style={{ whiteSpace: "pre-wrap" }}>{citationParts(message.content, message.id, message.sources).map((part, index) => part.href ? <a key={index} href={part.href}>{part.value}</a> : part.value)}</div>
            : message.content ? <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath, [remarkCitations, { messageId: message.id, sources: message.sources }]]} rehypePlugins={[rehypeHighlight, rehypeKatex]} components={MARKDOWN_COMPONENTS}>{message.content}</ReactMarkdown>
            : streaming ? <span className="typing-cursor" aria-label="Generating" /> : <span className="muted-response">No response was saved.</span>}
          {streaming && message.content && <span className="typing-cursor" />}
        </div>}
        {!isUser && message.sources?.length > 0 && <div className="source-grid">{message.sources.map((source, index) => <SourceCard key={`${source.url}-${index}`} source={source} messageId={message.id} />)}</div>}
        {promptContext && <p style={{ color: "var(--text-soft)", fontSize: "12px", marginTop: "8px" }}>{promptContext}</p>}
        {!editing && <div className="message-actions">
          <CopyButton label="Copy message" read={() => message.content} />
          {message.role === "assistant" && !disabled && !message.id.startsWith("stream-") && <Link className="save-reply" href={`/library?reply=${encodeURIComponent(message.id)}${projectId ? "&project=" + encodeURIComponent(projectId) : ""}`}><Library size={13} />Save to library</Link>}
          {isUser && <button onClick={() => { setDraft(message.content); setEditing(true); }} disabled={disabled} title="Edit and resend"><Pencil size={13} /><span>Edit</span></button>}
          {!isUser && !streaming && message.model_provider !== "memory" && <button onClick={onRegenerate} disabled={disabled} title="Regenerate response"><Activity size={13} /><span>Regenerate</span></button>}
        </div>}
      </div>
    </article>
  );
}

function SourceCard({ source, messageId, compact = false }: { source: Source; messageId?: string; compact?: boolean }) {
  const external = source.url.startsWith("https://") || source.url.startsWith("http://");
  const privateSource = source.url.startsWith("/api/projects/");
  const scholarly = source.kind === "academic" || source.kind === "preprint";
  const excerpts = compact ? [] : sourceExcerpts(source);
  const href = scholarly ? catalogueLink(source.url, source.provider)
    : privateSource ? (source.reader_path ? withPassageHash(source.reader_path, source.passage_sha256, source.url) : `${apiBase}${source.url}`)
    : external ? source.url : null;
  const description = [source.authors, !scholarly && (source.published || source.year), source.venue].filter(Boolean).join(" · ");
  return <div id={messageId && source.n ? `source-${messageId}-${source.n}` : undefined} tabIndex={messageId && source.n ? -1 : undefined} className={`source-card ${compact ? "compact" : ""} ${scholarly ? "scientific-source" : ""}`}>
    <span className="source-kind">
      {source.n ? `[${source.n}] ` : ""}
      {scholarly ? providerName(source.provider) : source.kind || "REFERENCE"}
    </span>
    {href ? <a href={href} target="_blank" rel="noopener noreferrer">{source.title}</a> : <strong>{source.title}</strong>}
    {scholarly && <small>
      {publicationKind(source.publication_type ?? (source.kind === "preprint" ? "preprint" : undefined))} · {publicationDates(source)}
    </small>}
    {description && <small>{description}</small>}
    {scholarly && <small>Catalogue metadata</small>}
    {excerpts.length > 0 && <div className="source-excerpts">
      <small>{excerpts.length === 1 ? "Cited passage" : "Cited passages"}</small>
      {excerpts.map(({ text, start }) => <blockquote key={start}>{text}</blockquote>)}
    </div>}
    {source.snippet && excerpts.length > 0 && !(excerpts.length === 1 && excerpts[0].text === source.snippet) &&
      <details className="source-context"><summary>Read in context</summary><p>{source.snippet}</p></details>}
    {source.snippet && !excerpts.length && (scholarly ? <details open={!compact && source.snippet.length <= 240}>
      <summary>Abstract excerpt</summary>
      <p>{source.snippet}</p>
    </details> : <p>{source.snippet}</p>)}
    {source.attribution && <small>{source.attribution}</small>}
    {!scholarly && !compact && source.retrieved_at && <small>Retrieved {source.retrieved_at.slice(0, 10)}</small>}
  </div>;
}
