import { useState } from "react";
import { makeGame } from "./pairs";
import { save } from "./files";

const sample = "Length | metre\nTime | second\nForce | newton\nEnergy | joule\nPower | watt\nPressure | pascal";

export default function Game({ initial }: { initial: string }) {
  const draft = initial.split("\n").filter(row => row.includes("|")).join("\n");
  const useDraft = draft.length <= 860 && !!makeGame("", draft);
  const [title, setTitle] = useState(useDraft ? "Match the pairs" : "Match the units");
  const [terms, setTerms] = useState(useDraft ? draft : sample);
  const source = makeGame(title.trim() || "Match the pairs", terms);
  return <>
    <p>{useDraft ? "Review the pairs from your draft." : "Replace the examples or use Draft game pairs in Learn & code. Choose Export under the answer, then Make a game."}</p>
    <label>Game title<input value={title} maxLength={52} onChange={e => setTitle(e.target.value)} /></label>
    <label>Pairs · one per line, separated by |<textarea rows={4} value={terms} maxLength={860} onChange={e => setTerms(e.target.value)} /></label>
    {source ? <>
      <div className="creative-actions"><button onClick={() => save(new Blob([source], {type:"text/html"}), "medha-match.html")}>Download playable HTML</button></div>
      <iframe title="Memory game preview" sandbox="allow-scripts" referrerPolicy="no-referrer" srcDoc={source} />
    </> : <p role="alert">Enter 2–10 unique pairs. Each card needs 1–40 characters.</p>}
  </>;
}
