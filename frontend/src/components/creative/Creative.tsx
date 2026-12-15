import { useEffect, useRef, useState } from "react";
import { X, Download, ScanEye, Orbit, GraduationCap, Gamepad2, FileText, Film } from "lucide-react";
import Link from "next/link";
import { apiBase } from "@/lib/api";
import Motion from "./Motion";
import Vision from "./Vision";
import Game from "./Game";
import { save } from "./files";
import "./creative.css";

const tabs = [
  { name: "Learn & code", icon: GraduationCap },
  { name: "Photo & video", icon: ScanEye },
  { name: "Simulate", icon: Orbit },
  { name: "Make a game", icon: Gamepad2 },
  { name: "Export", icon: FileText },
  { name: "Image & clip", icon: Film },
];

function Documents({ content }: { content: string }) {
  const [text, setText] = useState(content);
  const [title, setTitle] = useState("Medha notes");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  async function download(kind: string) {
    setBusy(true); setNotice("");
    try {
      const response = await fetch(apiBase + "/api/creative/export/" + kind, {
        method:"POST", credentials:"include", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({title, text}),
      });
      if (!response.ok) {
        const info = await response.json().catch(() => ({}));
        throw new Error(typeof info?.detail === "string" ? info.detail : "Check the length and content of the draft.");
      }
      save(await response.blob(), "medha." + kind);
      setNotice(kind.toUpperCase() + " export ready.");
    } catch (error) { setNotice(error instanceof Error ? error.message : "Export failed."); }
    finally { setBusy(false); }
  }
  const snippets = Array.from(text.matchAll(/^```([\w+-]*)[^\n]*\n([\s\S]*?)^```\s*$/gm));
  return <>
    <label>Document title<input value={title} maxLength={90} onChange={e => setTitle(e.target.value)} /></label>
    <label>Text · use ## headings to start new sections<textarea rows={8} value={text} onChange={e => setText(e.target.value)} placeholder="Write here or select Export under a chat reply." /></label>
    <p>{text.length.toLocaleString()} / 20,000 characters. Review the content before saving. Export sends this draft to Medha for formatting.</p>
    <div className="creative-actions">
      {["pdf","docx","pptx"].map(kind => <button key={kind} disabled={busy || !text.trim() || !title.trim() || text.length > 20000} onClick={() => void download(kind)}><Download size={14}/>{kind.toUpperCase()}</button>)}
      <button disabled={!text.trim()} onClick={() => save(new Blob([text],{type:"text/markdown"}),"notes.md")}>Markdown</button>
    </div>
    {snippets.length > 0 && <><p>Review generated code before running it. Code blocks download as plain text.</p><div className="creative-actions">{snippets.map(([,language,code], i) =>
      <button key={i} onClick={() => save(new Blob([code],{type:"text/plain"}),"snippet-" + (i+1) + ".txt")}>Code {i+1} · {language || "Text"}</button>)}</div></>}
    {notice && <p role="status">{notice}</p>}
  </>;
}

function Learn({ ask, initial }: { ask: (text: string, code?: boolean) => void; initial: string }) {
  const [topic, setTopic] = useState(initial.slice(0, 2500));
  const [level, setLevel] = useState("beginner");
  const [language, setLanguage] = useState("Python");
  return <>
    <label>What would you like to explore?<textarea rows={3} value={topic} maxLength={2500} onChange={e => setTopic(e.target.value)} placeholder="For example, why a pendulum swings, or how to sort a list" /></label>
    <div className="creative-pair">
      <label>Experience<select value={level} onChange={e=>setLevel(e.target.value)}>{["beginner", "intermediate learner", "advanced learner"].map(v => <option key={v}>{v}</option>)}</select></label>
      <label>Coding language<select value={language} onChange={e=>setLanguage(e.target.value)}>{["Python", "JavaScript", "TypeScript", "C++", "Java", "SQL"].map(v => <option key={v}>{v}</option>)}</select></label>
    </div>
    <p>Pick a format and review the prompt in chat. Ask follow-up questions in the same conversation.</p>
    <fieldset disabled={!topic.trim()} className="creative-actions">
      <button onClick={() => ask("Teach me as a " + level + ". Use short sections with ## headings. Start with intuition, give a worked example with a check, and end with one practice question. Wait for my answer. Topic: " + topic)}>Teach me</button>
      <button onClick={() => ask("Write a " + language + " solution for this task. Include code in a fenced block, a short explanation for a " + level + ", and test cases with expected results. Be clear about anything untested. Task: " + topic, true)}>Write code</button>
      <button onClick={() => ask("Draft an accurate five-slide presentation for a " + level + ". Begin each slide with a ## heading and give up to three concise bullets per slide. State assumptions and uncertainty. Topic: " + topic)}>Draft slides</button>
      <button onClick={() => ask("For a matching game, give six pairs about this topic. Each line must contain a term, a vertical bar and its meaning. Use distinct labels up to 40 characters. No headings or extra text. Topic: " + topic)}>Draft game pairs</button>
      <button onClick={() => ask("Give me a short lesson on " + topic + " suitable for a " + level + ". Then quiz me one question at a time and give feedback on each answer before advancing.")}>Quiz me</button>
    </fieldset>
  </>;
}

export default function Creative({ draft, reply, projectId, close, ask }: {
  draft: string; reply: boolean; projectId: string | null; close: () => void;
  ask: (prompt: string, code?: boolean) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [tab, setTab] = useState(reply ? 4 : 0);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  return <dialog ref={dialog} className="creative" aria-labelledby="creative-heading" onCancel={close}>
    <header><h2 id="creative-heading">Create & learn</h2><button onClick={close} aria-label="Close creative tools"><X size={18}/></button></header>
    <nav aria-label="Creative tools">{tabs.map(({name,icon:Icon},i) => <button key={name} aria-pressed={tab===i} onClick={()=>setTab(i)}><Icon size={15}/>{name}</button>)}</nav>
    <section hidden={tab!==0}><Learn ask={ask} initial={reply ? "" : draft}/></section>
    {tab===1 && <section><Vision ask={ask}/></section>}
    {tab===2 && <section><Motion ask={ask}/></section>}
    {tab===5 && <section><Motion ask={ask} poster={draft}/><p>For general image prompts use the optional <Link href={projectId ? "/library?project="+encodeURIComponent(projectId) : "/library"}>Project library image generator</Link>.</p></section>}
    {tab===3 && <section><Game initial={draft}/></section>}
    <section hidden={tab!==4}><Documents content={draft}/></section>
  </dialog>;
}
