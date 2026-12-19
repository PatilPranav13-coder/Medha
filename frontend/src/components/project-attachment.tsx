import { useRef, useState, type FormEvent } from "react";
import { Check, FileText, FolderPlus, FolderOpen, LoaderCircle, Upload, X } from "lucide-react";
import { api, type Project } from "@/lib/api";
import { supportedFiles } from "../app/library/types";
import { Overlay } from "./workspace-ui";

export function fileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function fileProblem(file: File) {
  const suffix = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
  if (!supportedFiles.split(",").includes(suffix)) return "Choose an image, PDF, Word document, text, code or CSV file.";
  return "";
}

export function ProjectAttachment({ projects, project, initialFile, multiple, hasConversation, onSave, close }: {
  projects: Project[];
  project: Project | null;
  initialFile: File | null;
  multiple?: boolean;
  hasConversation: boolean;
  onSave: (target: Project, file: File, created: boolean) => void;
  close: () => void;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState(initialFile);
  const [creating, setCreating] = useState(!projects.length);
  const [selected, setSelected] = useState(project?.id ?? "");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(multiple ? "Choose one file at a time." : "");
  const destination = projects.find(item => item.id === selected);
  const newThread = hasConversation && (creating || !project || destination?.id !== project.id);
  const problem = file && fileProblem(file);
  const valid = !!file && !problem && (creating ? !!name.trim() : !!destination);

  function choose(files: FileList | null) {
    if (!files?.length) return;
    setFile(files.length === 1 ? files[0] : null);
    setError(files.length === 1 ? "" : "Choose one file at a time.");
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!valid || !file || busy) return;
    setBusy(true);
    setError("");
    try {
      const target = creating
        ? await api<Project>("/api/projects", { method: "POST", body: JSON.stringify({ name: name.trim() }) })
        : destination;
      if (target) onSave(target, file, creating);
    } catch (cause) {
      setBusy(false);
      setError(cause instanceof Error ? cause.message : "Could not create a project.");
    }
  }

  return <Overlay name="Attach a project file" side="center" close={() => { if (!busy) close(); }}>
    <form className="modal-card attach-form" onSubmit={submit}>
      <div className="modal-head">
        <div><span className="eyebrow">PROJECT FILES</span><h2>Attach a file</h2></div>
        <button type="button" className="icon-button" disabled={busy} onClick={close} aria-label="Cancel attachment"><X size={18} /></button>
      </div>
      <fieldset disabled={busy}>
        <input ref={picker} className="visually-hidden" tabIndex={-1} type="file" aria-label="Choose a project file"
          accept={supportedFiles} onChange={event => { choose(event.target.files); event.target.value = ""; }} />
        <button type="button" className={file ? "file-drop has-file" : "file-drop"} onClick={() => picker.current?.click()}
          onDragOver={event => event.preventDefault()} onDrop={event => {
            event.preventDefault();
            event.stopPropagation();
            if (!busy) choose(event.dataTransfer.files);
          }}>
          <span className="file-glyph">{file ? <FileText size={21} /> : <Upload size={21} />}</span>
          {file ? <span><strong>{file.name}</strong><small>{fileSize(file.size)} · Choose another file</small></span>
            : <span><strong>Choose a file or drop it here</strong><small>Images, documents, code and CSV</small></span>}
        </button>
        {projects.length > 0 && <div className="destination-switch" role="group" aria-label="Save to">
          <button type="button" aria-pressed={!creating} onClick={() => setCreating(false)}><FolderOpen size={16} />Existing</button>
          <button type="button" aria-pressed={creating} onClick={() => setCreating(true)}><FolderPlus size={16} />New project</button>
        </div>}
        {creating ? <label>New project name
          <input required maxLength={120} placeholder="e.g. Circuit design" value={name} onChange={e => setName(e.target.value)} />
        </label> : <label>Save to project
          <select required value={selected} onChange={e => setSelected(e.target.value)}>
            <option value="" disabled>Choose a project</option>
            {projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>}
        <p>{newThread ? "Your draft will open in a new project chat. The current conversation stays in your history."
          : "Files are saved in the project library and available to chats in that project."}</p>
        {(problem || error) && <div role="alert" className="inline-error">{problem || error}</div>}
        <div className="modal-actions">
          <button type="button" className="secondary-button" onClick={close}>Cancel</button>
          <button type="submit" className="primary-button" disabled={!valid}>
            {busy ? <LoaderCircle className="spin" size={16} /> : <Upload size={16} />}
            {creating ? "Create and upload" : "Upload file"}
          </button>
        </div>
      </fieldset>
    </form>
  </Overlay>;
}

export type UploadState = { projectId: string; filename: string } & (
  | { status: "uploading" }
  | { status: "saved"; documentId: string }
  | { status: "failed"; message: string }
);

export function UploadNotice({ upload, dismiss }: { upload: UploadState; dismiss: () => void }) {
  return <div className="upload-notice" data-state={upload.status} role={upload.status === "failed" ? "alert" : "status"}>
    {upload.status === "uploading" ? <LoaderCircle size={16} className="spin" />
      : upload.status === "saved" ? <Check size={17} /> : <FileText size={16} />}
    <div><strong title={upload.filename}>{upload.filename}</strong>
      <span>{upload.status === "failed" ? upload.message : upload.status === "saved" ? "Saved to project" : "Uploading…"}</span>
    </div>
    {upload.status !== "uploading" && <button type="button" className="small-icon-button" aria-label="Dismiss file status" onClick={dismiss}>
      <X size={16} />
    </button>}
  </div>;
}
