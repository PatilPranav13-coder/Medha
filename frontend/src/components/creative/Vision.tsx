import { useEffect, useRef, useState } from "react";
import { tabUrl } from "./media";
import { api } from "@/lib/api";

type Result = { at: string; labels: string; preview: string };
type Prediction = { label: string; score: number };

function waitFor(video: HTMLVideoElement, event: string, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const timer = window.setTimeout(failed, 12000);
    function close() {
      clearTimeout(timer);
      video.removeEventListener(event, ready);
      video.removeEventListener("error", failed);
      signal.removeEventListener("abort", failed);
    }
    function failed() { close(); reject(new Error("Video could not be read. Try a different clip.")); }
    function ready() { close(); resolve(); }
    video.addEventListener(event, ready);
    video.addEventListener("error", failed);
    signal.addEventListener("abort", failed, {once: true});
    if (signal.aborted) failed();
  });
}

export default function Vision({ ask }: { ask: (prompt: string) => void }) {
  const [items, setItems] = useState<Result[]>([]);
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [link, setLink] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const active = useRef<AbortController | null>(null);
  const sharing = useRef<MediaStream | null>(null);
  const href = tabUrl(link);
  function stop() {
    active.current?.abort();
    sharing.current?.getTracks().forEach(track => track.stop());
    sharing.current = null;
  }
  useEffect(() => () => stop(), []);

  async function inspect(media: File | null) {
    if (active.current) return;
    const job = new AbortController();
    active.current = job;
    const signal = job.signal;
    setBusy(true); setNotice(""); setItems([]);
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true;
    let url = "";
    async function frame(source: ImageBitmap | HTMLVideoElement, at: string) {
      signal.throwIfAborted();
      const w = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
      const h = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
      if (!w || !h || w*h > 32000000) throw new Error("Use media up to 32 megapixels per frame.");
      const side = Math.min(w,h);
      const view = document.createElement("canvas");
      view.width = view.height = 224;
      const ctx = view.getContext("2d")!;
      ctx.fillStyle = "white"; ctx.fillRect(0, 0, 224, 224);
      ctx.drawImage(source, (w-side)/2, (h-side)/2, side, side, 0, 0, 224, 224);
      const pixels = ctx.getImageData(0,0,224,224).data;
      const rgb = new Uint8Array(224*224*3);
      for (let i = 0, j = 0; i < pixels.length; i+=4) {
        rgb[j++] = pixels[i]; rgb[j++] = pixels[i+1]; rgb[j++] = pixels[i+2];
      }
      const result = await api<{ predictions: Prediction[] }>("/api/creative/vision", {
        method: "POST", headers: {"Content-Type":"application/octet-stream"}, body: rgb, signal
      });
      signal.throwIfAborted();
      const labels = result.predictions.map(p => p.label + " " + (p.score*100).toFixed(1) + "%").join(" · ");
      setItems(prev => [...prev, {at, labels, preview: view.toDataURL("image/jpeg", .75)}]);
    }
    try {
      if (media && ["image/jpeg","image/webp","image/png"].includes(media.type)) {
        if (media.size > 16*1024**2) throw new Error("Choose an image under 16 MB.");
        const bitmap = await createImageBitmap(media);
        try { await frame(bitmap, "Photo"); } finally { bitmap.close(); }
      } else if (media) {
        if (!["video/mp4","video/webm","video/quicktime"].includes(media.type) || media.size > 512*1024**2)
          throw new Error("Choose a browser-readable MP4, WebM or MOV under 512 MB.");
        url = URL.createObjectURL(media);
        const loaded = waitFor(video, "loadeddata", signal);
        video.src = url;
        await loaded;
        if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error("Use a clip with a known duration.");
        for (const fraction of [0.1, 0.36, 0.63, 0.9]) {
          const sought = waitFor(video, "seeked", signal);
          video.currentTime = video.duration * fraction;
          await sought;
          await frame(video, video.currentTime.toFixed(2) + " s");
        }
      } else {
        if (!navigator.mediaDevices?.getDisplayMedia) throw new Error("Tab sharing requires a supported desktop browser and a secure connection.");
        const stream = await navigator.mediaDevices.getDisplayMedia({ video: {displaySurface:"browser"}, audio:false });
        sharing.current = stream;
        signal.throwIfAborted();
        const track = stream.getVideoTracks()[0];
        if (track?.getSettings().displaySurface !== "browser") throw new Error("Choose a single browser tab. Window and screen capture are disabled.");
        track.onended = () => job.abort();
        const timeout = window.setTimeout(() => job.abort(), 15000);
        signal.addEventListener("abort", () => track.stop(), {once: true});
        try {
          video.srcObject = stream;
          await video.play();
          const start = performance.now();
          for (let i=0; i<4; i++) {
            await new Promise(resolve => setTimeout(resolve, 900));
            signal.throwIfAborted();
            await frame(video, "+" + ((performance.now()-start)/1000).toFixed(1) + " s");
          }
        } finally { clearTimeout(timeout); }
      }
      setNotice("Analysis complete. Review the predictions before using them in chat.");
    } catch (error) {
      setNotice(signal.aborted ? "Capture stopped." : error instanceof Error ? error.message : "Cannot inspect this media.");
    } finally {
      video.pause(); video.srcObject = null; video.removeAttribute("src"); video.load();
      if (url) URL.revokeObjectURL(url);
      streamCleanup();
    }
  }
  function streamCleanup() {
    stop();
    active.current = null;
    setBusy(false);
  }

  return <>
    <p>ResNet-18 ranks 1,000 familiar objects. It can mistake unfamiliar objects for known ones. Scores describe a square center crop, without speech or captions.</p>
    <p>Analyze file sends one photo crop or four sampled video crops to this Medha server. The original file and audio stay on your device.</p>
    <label>Photo or video<input type="file" disabled={busy} accept="image/png,image/webp,image/jpeg,video/mp4,video/webm,video/quicktime" onChange={e => { setFile(e.target.files?.[0] ?? null); setItems([]); setNotice(""); }} /></label>
    <div className="creative-actions"><button disabled={!file || busy} onClick={() => void inspect(file)}>Analyze file</button></div>
    <label>YouTube video, Short or Instagram Reel<input type="url" value={link} placeholder="https://…" onChange={e => setLink(e.target.value)} /></label>
    {link && !href && <p>Use a YouTube watch, youtu.be, Shorts or Instagram Reel link.</p>}
    <p>Play a video you have permission to share, then select its tab. Four frames from the visible tab, including any overlays, go to this Medha server. No audio or original file is sent. Sharing stops automatically.</p>
    <div className="creative-actions">
      {href && <a href={href} target="_blank" rel="noopener noreferrer">Open video ↗</a>}
      <button onClick={() => void inspect(null)} disabled={busy}>Share a playing tab</button>
      {busy && <button onClick={stop}>Stop</button>}
    </div>
    <p role="status">{busy ? "Reading frames…" : notice}</p>
    {items.map((item, i) => <div className="creative-frame" key={i}>
      {/* Local canvas previews are never sent through an image optimizer. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={item.preview} width="68" height="68" alt={"Analyzed crop " + (i+1)} />
      <div><strong>{item.at}</strong><p>{item.labels}</p></div>
    </div>)}
    {!!items.length && !busy && <button onClick={() => ask("Discuss these uncertain ImageNet predictions. You have only sampled object labels, no audio or full video. Separate likely observations from speculation.\n" + items.map(v => v.at + " — " + v.labels).join("\n"))}>Discuss labels in chat</button>}
  </>;
}
