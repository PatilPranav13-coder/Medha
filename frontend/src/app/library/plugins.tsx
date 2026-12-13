import { FormEvent, useEffect, useRef, useState } from "react";
import { ChartLine, FilePenLine, ImageIcon, Shapes } from "lucide-react";
import { api, DocumentFile } from "../../lib/api";
import { InstalledPlugin, PluginId } from "./types";

const info = {
  symbols: { icon: Shapes, detail: "Draw a flowchart symbol or identify one centered outline in an image preview.", setup: "The local flowchart model is unavailable." },
  chart: { icon: ChartLine, detail: "Plot a series of x,y measurements as an SVG image.", setup: "" },
  document: { icon: FilePenLine, detail: "Draft a Markdown document with the configured Medha model.", setup: "A text model must be configured on this deployment." },
  image: { icon: ImageIcon, detail: "Generate a PNG from a prompt with the configured image service.", setup: "An image service must be configured on this deployment." },
};

export function PluginPanel({ project, onSaved }: { project: string; onSaved: (name: string) => void }) {
  const path = `/api/projects/${project}/library`;
  const [plugins, setPlugins] = useState<InstalledPlugin[]>([]);
  const [tool, setTool] = useState<PluginId | null>(null);
  const [title, setTitle] = useState("");
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const retry = useRef({ signature: "", id: "" });

  useEffect(() => {
    const controller = new AbortController();
    api<InstalledPlugin[]>(path + "/plugins", { signal: controller.signal }).then(setPlugins)
      .catch(e => { if (!controller.signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [path]);

  async function toggle(plugin: InstalledPlugin) {
    setBusy(true); setError("");
    try {
      await api(path + "/plugins/" + plugin.id, { method: plugin.enabled ? "DELETE" : "POST" });
      setPlugins(current => current.map(p => p.id === plugin.id ? { ...p, enabled: !p.enabled } : p));
      if (tool === plugin.id) setTool(null);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not update this plugin."); }
    finally { setBusy(false); }
  }

  function open(id: PluginId) {
    setTool(id); setError(""); setTitle(""); setInput(id === "symbols" ? "process" : ""); retry.current.signature = "";
  }

  async function run(e: FormEvent) {
    e.preventDefault();
    if (!tool) return;
    setBusy(true); setError("");
    try {
      const data: Record<string, unknown> = { plugin: tool, title: title.trim() };
      if (tool === "chart") {
        const points = input.trim().split(/\r?\n/).map(line => line.split(",").map(n => n.trim()));
        if (points.length < 2 || points.length > 1000 || points.some(pair =>
          pair.length !== 2 || pair.some(n => !n || !Number.isFinite(Number(n)) || Math.abs(Number(n)) > 1e100))) {
          throw new Error("Enter 2 to 1,000 lines with two finite numbers per line, separated by a comma.");
        }
        data.points = points.map(pair => pair.map(Number));
      } else if (tool === "symbols") data.shape = input;
      else data.prompt = input.trim();
      const signature = JSON.stringify(data);
      if (retry.current.signature !== signature) retry.current = { signature, id: crypto.randomUUID() };
      const file = await api<DocumentFile>(path + "/generate", { method: "POST",
        body: JSON.stringify({ ...data, request_id: retry.current.id }) });
      onSaved(file.filename);
    } catch (e) { setError(e instanceof Error ? e.message : "Generation failed."); }
    finally { setBusy(false); }
  }

  return <section className="library-plugins">
    <h2>Project plugins</h2>
    {plugins.map(plugin => {
      const conf = info[plugin.id], Icon = conf.icon;
      return <div key={plugin.id} className="library-plugin">
        <Icon size={22} />
        <div><h3>{plugin.name}</h3><p>{conf.detail}</p>{!plugin.available && <small>{conf.setup}</small>}</div>
        <div className="library-plugin-actions">
          {plugin.enabled && plugin.available && <button className="primary-button" disabled={busy} onClick={() => open(plugin.id)}>Open {plugin.name.toLowerCase()}</button>}
          <button className="secondary-button" disabled={busy} onClick={() => void toggle(plugin)} aria-label={`${plugin.enabled ? "Disable" : "Enable"} ${plugin.name}`}>{plugin.enabled ? "Disable" : "Enable"}</button>
        </div>
      </div>;
    })}
    {tool && <form className="project-form library-generator" onSubmit={run}>
      <h3>{plugins.find(p => p.id === tool)?.name}</h3>
      <label>File title<input required maxLength={100} value={title} disabled={busy} onChange={e => setTitle(e.target.value)} placeholder="e.g. Temperature profile" /></label>
      {tool === "symbols" ? <label>Flowchart symbol
        <select value={input} disabled={busy} onChange={e => setInput(e.target.value)}>
          {["process", "decision", "connector", "terminal", "data", "merge"].map(name =>
            <option key={name} value={name}>{name[0].toUpperCase() + name.slice(1)}</option>)}
        </select>
      </label> : <label>{tool === "chart" ? "Coordinates (one x,y pair per line)" : "Prompt"}<textarea required rows={5} value={input}
        disabled={busy} maxLength={tool === "chart" ? 65000 : 4000} placeholder={tool === "chart" ? "0,20\n1,24\n2,31" : "Describe what the file should contain."} onChange={e => setInput(e.target.value)} /></label>}
      <div className="library-actions"><button className="primary-button" disabled={busy || !input.trim() || !title.trim()}>{busy ? "Generating…" : "Generate and save"}</button>
        <button className="secondary-button" type="button" disabled={busy} onClick={() => setTool(null)}>Cancel</button></div>
    </form>}
    {!plugins.length && !error && <p role="status">Loading plugins…</p>}
    {error && <p role="alert">{error}</p>}
  </section>;
}
