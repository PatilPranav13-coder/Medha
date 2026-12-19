import { useEffect, useRef, useState, type ReactNode } from "react";
import type { ExtraProps } from "react-markdown";
import { Check, Code2, Copy, WrapText, X } from "lucide-react";
import { Overlay } from "./workspace-ui";

export function CopyButton({ label, read }: { label: string; read: () => string }) {
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState<string | null>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timer.current), []);
  useEffect(() => {
    if (manual !== null) {
      field.current?.focus();
      field.current?.select();
    }
  }, [manual]);

  async function copy() {
    const value = read();
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
      setManual(value);
    }
  }

  return <>
    <button type="button" className="copy-control" title={label} aria-label={label} onClick={copy}>
      {copied ? <Check size={15} /> : <Copy size={15} />}
      <span aria-live="polite">{copied ? "Copied" : "Copy"}</span>
    </button>
    {manual !== null && <Overlay name="Copy manually" side="center" close={() => setManual(null)}>
      <section className="modal-card manual-copy">
        <div className="modal-head"><h2>Copy manually</h2>
          <button className="icon-button" aria-label="Close manual copy" onClick={() => setManual(null)}><X size={18} /></button>
        </div>
        <p>Clipboard access is unavailable. Use your device’s Copy command on the selected text.</p>
        <textarea ref={field} aria-label="Text to copy" readOnly rows={6} value={manual} />
        <button className="secondary-button" onClick={() => { field.current?.focus(); field.current?.select(); }}>Select all</button>
      </section>
    </Overlay>}
  </>;
}

export function CodeBlock({ node, children }: ExtraProps & { children?: ReactNode }) {
  const code = useRef<HTMLPreElement>(null);
  const [wrap, setWrap] = useState(false);
  const child = node?.children[0];
  const classes = child?.type === "element" ? child.properties.className : [];
  const language = Array.isArray(classes) ? classes.find(item => typeof item === "string" && item.startsWith("language-")) : "";
  const name = typeof language === "string" ? language.slice(9) : "";

  return <div className="code-block">
    <div className="code-tools">
      <span className="language-label"><Code2 size={15} /><span>{name || "Code"}</span></span>
      <button type="button" aria-label="Wrap lines" title="Wrap lines" aria-pressed={wrap} onClick={() => setWrap(value => !value)}>
        <WrapText size={16} /><span>Wrap</span>
      </button>
      <CopyButton label="Copy code" read={() => (code.current?.textContent ?? "").replace(/\n$/, "")} />
    </div>
    <pre ref={code} tabIndex={0} aria-label={name ? `${name} code` : "Code"} className={wrap ? "code-frame wrapped" : "code-frame"}>{children}</pre>
  </div>;
}
