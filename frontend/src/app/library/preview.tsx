import { useEffect, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { Download, X } from "lucide-react";
import { api, apiBase } from "../../lib/api";
import { InstalledPlugin, LibraryItem, originalPath, producerNames } from "./types";

async function symbolPixels(url: string): Promise<number[]> {
  const response = await fetch(url, { credentials: "include", cache: "no-store" });
  if (!response.ok) throw new Error("Could not open this image.");
  const bitmap = await createImageBitmap(await response.blob());
  try {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 32;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Image processing is unavailable in this browser.");
    const scale = 32 / Math.max(bitmap.width, bitmap.height);
    const w = scale * bitmap.width, h = scale * bitmap.height;
    context.fillStyle = "#fff";
    context.fillRect(0, 0, 32, 32);
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, (32 - w) / 2, (32 - h) / 2, w, h);
    const rgba = context.getImageData(0, 0, 32, 32).data;
    const pixels = [];
    for (let i = 0; i < rgba.length; i += 4) {
      pixels.push(Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]));
    }
    return pixels;
  } finally { bitmap.close(); }
}

function IdentifySymbol({ project, url }: { project: string; url: string }) {
  const [enabled, setEnabled] = useState(false);
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState("");
  const path = `/api/projects/${project}/library`;
  useEffect(() => {
    const controller = new AbortController();
    api<InstalledPlugin[]>(path + "/plugins", { signal: controller.signal })
      .then(items => setEnabled(items.some(p => p.id === "symbols" && p.enabled && p.available)))
      .catch(() => setEnabled(false));
    return () => controller.abort();
  }, [path]);

  async function identify() {
    setPending(true);
    setResult("");
    try {
      const pixels = await symbolPixels(url);
      const { symbol } = await api<{ symbol: string | null }>(path + "/symbols/recognize", {
        method: "POST", body: JSON.stringify({ pixels }),
      });
      setResult(symbol ? `Possible flowchart symbol — ${symbol}` : "No clear match. Try one centered dark outline on white.");
    } catch (e) { setResult(e instanceof Error ? e.message : "Could not identify this symbol."); }
    finally { setPending(false); }
  }
  if (!enabled) return null;
  return <div>
    <button className="secondary-button" disabled={pending} onClick={() => void identify()}>
      {pending ? "Identifying…" : "Identify flowchart symbol"}
    </button>
    {result && <p role="status">{result}</p>}
  </div>;
}

export function Preview({ project, item, onClose, onDelete }: { project: string; item: LibraryItem;
  onClose: () => void; onDelete: () => void }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState(false);
  const original = originalPath(project, item);
  const filePath = `/api/projects/${project}/documents/${item.id}`;
  useEffect(() => {
    if (item.kind === "image" || item.extension === ".doc") return;
    const controller = new AbortController();
    async function load() {
      if (item.record_type === "file") {
        const preview = await api<{ text: string; truncated: boolean }>(filePath + "/preview", { signal: controller.signal });
        setText(preview.text + (preview.truncated ? "\n…" : ""));
      } else {
        const res = await fetch(apiBase + original, { credentials: "include", cache: "no-store", signal: controller.signal });
        if (!res.ok) throw new Error("Could not read this report.");
        setText(await res.text());
      }
    }
    load().catch(e => { if (!controller.signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [item, original, filePath]);

  async function remove() {
    if (!window.confirm(`Delete “${item.name}” and its stored original from this project?`)) return;
    setDeleting(true);
    try { await api(filePath, { method: "DELETE" }); onDelete(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not delete this file."); setDeleting(false); }
  }

  return <section className="library-preview" aria-label="File preview">
    <div className="library-actions"><h2>{item.name}</h2><button className="icon-button" aria-label="Close preview" onClick={onClose}><X size={18} /></button></div>
    <p>{producerNames[item.producer]} · {item.extension.slice(1).toUpperCase()}</p>
    {item.kind === "image" && item.original_available ? <Image className="library-large-image" src={apiBase + original} unoptimized width={720} height={420} alt={item.name} onError={() => setError("The image preview could not load.")} /> :
      item.extension === ".doc" ? <p>Download the Word file to open it in a document editor.</p> :
      <pre>{text ?? (error ? "" : "Loading preview…")}{text === "" && "This file has no extracted text."}</pre>}
    {item.kind === "image" && item.original_available && item.extension !== ".svg" &&
      <IdentifySymbol key={original} project={project} url={apiBase + original} />}
    {error && <p role="alert">{error}</p>}
    <div className="library-actions">
      {item.original_available && <a className="secondary-button" href={apiBase + original + (item.record_type === "file" ? "?download=true" : "")} download><Download size={15} />Download file</a>}
      {item.extension === ".pdf" && <Link className="secondary-button" href={`/papers/reader?project=${project}&document=${item.id}`}>Read pages</Link>}
      {item.record_type === "file" && <button className="secondary-button" disabled={deleting} onClick={() => void remove()}>Delete file</button>}
    </div>
    {!item.original_available && <p>This older upload has a stored text preview. Its original file is unavailable.</p>}
  </section>;
}
