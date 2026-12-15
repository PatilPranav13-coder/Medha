import { useEffect, useRef, useState } from "react";
import { draw, examples, oscillator, type System } from "./experiment";
import { captions, drawPoster, palettes } from "./poster";
import { save } from "./files";

export default function Motion({ ask, poster }: { poster?: string; ask: (prompt: string) => void }) {
  const [system, setSystem] = useState<System>("pendulum");
  const [value, setValue] = useState(1);
  const art = poster !== undefined;
  const [title, setTitle] = useState("");
  const [theme, setTheme] = useState<keyof typeof palettes>("Dusk");
  const [script, setScript] = useState(() => captions(poster || "A question worth asking\nA test we can repeat\nA result we can explain").join("\n"));
  const name = art ? "poster" : system;
  const [running, setRunning] = useState(false);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState("");
  const canvas = useRef<HTMLCanvasElement>(null);
  const active = useRef<MediaRecorder | null>(null);
  const timer = useRef(0);
  const t = useRef(0);
  const meta = examples[system];
  useEffect(() => {
    const target = canvas.current!;
    let id = 0, last = performance.now();
    const tick = (now: number) => {
      if (running) t.current += Math.max(0, now-last)/1000;
      last = now;
      if (art) drawPoster(target, title, script, theme, t.current);
      else draw(target, system, value, t.current, title);
      if (running) id = requestAnimationFrame(tick);
    };
    tick(last);
    return () => cancelAnimationFrame(id);
  }, [running, system, title, value, art, theme, script]);
  useEffect(() => () => {
    clearTimeout(timer.current);
    const recorder = active.current;
    if (recorder) {
      recorder.onstop = null;
      recorder.onerror = null;
      if (recorder.state !== "inactive") recorder.stop();
      recorder.stream.getTracks().forEach(track => track.stop());
    }
  }, []);

  function record() {
    const node = canvas.current!;
    setError("");
    let stream: MediaStream | undefined;
    try {
      const mime = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find(m => MediaRecorder.isTypeSupported(m));
      if (!mime) throw new Error();
      stream = node.captureStream(30);
      const recorder = new MediaRecorder(stream, {mimeType: mime});
      const chunks: Blob[] = [];
      active.current = recorder;
      recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      recorder.onerror = () => { setError("Recording failed. Keep this tab active and try again."); };
      recorder.onstop = () => {
        clearTimeout(timer.current);
        recorder.stream.getTracks().forEach(track => track.stop());
        active.current = null;
        setRunning(false); setRecording(false);
        if (chunks.length) save(new Blob(chunks, { type: mime }), name + (mime.includes("mp4") ? ".mp4" : ".webm"));
        else setError("The browser could not record a video.");
      };
      t.current = 0;
      if (art) drawPoster(node, title, script, theme, 0);
      else draw(node, system, value, 0, title);
      recorder.start();
      setRunning(true); setRecording(true);
      timer.current = window.setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 6000);
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      active.current = null;
      setError("Video recording requires a browser with canvas capture and MediaRecorder.");
    }
  }

  return <>
    <canvas ref={canvas} width="1000" height="600" aria-label={art ? "Animated poster preview" : meta.title + " simulation"} />
    <fieldset disabled={recording}>
      <div className="creative-pair">
        {art ? <label>Landscape palette<select value={theme} onChange={e => setTheme(e.target.value as keyof typeof palettes)}>
          {Object.keys(palettes).map(key => <option key={key}>{key}</option>)}
        </select></label> : <label>Experiment<select value={system} onChange={e => {
          const choice = e.target.value as System;
          setSystem(choice); setValue(examples[choice].initial); t.current = 0;
        }}>{Object.entries(examples).map(([key, opt]) => <option key={key} value={key}>{opt.title}</option>)}</select></label>}
        <label>Image title<input value={title} maxLength={44} placeholder={art ? "Field notes" : meta.title} onChange={e => setTitle(e.target.value)} /></label>
      </div>
      {art ? <>
        <label>Captions · up to three lines, 54 characters each<textarea rows={3} value={script} maxLength={500} onChange={e => setScript(e.target.value)} /></label>
        <p>Play to see all captions. Pause to save one frame. The clip uses the first 54 characters of each of the first three nonempty lines. Keep this tab active while recording.</p>
      </> : <label>{meta.label} · {value}<input type="range" value={value} min={meta.low} max={meta.high} step={meta.step} onChange={e => setValue(Number(e.target.value))}/></label>}
      <div className="creative-actions">
        <button onClick={() => setRunning(!running)}>{running ? "Pause" : "Play"}</button>
        <button onClick={() => canvas.current?.toBlob(b => { if (b) save(b, name + ".png"); })}>Save PNG</button>
        <button onClick={record}>{recording ? "Recording…" : "Save 6s video"}</button>
        {!art && <button onClick={() => ask("Teach me the physics of this experiment. " + meta.title + ", " + meta.label + " = " + value + ". " + meta.note + ". The calculated period is " + oscillator(system, value, 0).period.toFixed(3) + " seconds. Explain the equation, assumptions and a way to check it.")}>Explain in chat</button>}
      </div>
    </fieldset>
    {error && <p role="alert">{error}</p>}
  </>;
}
