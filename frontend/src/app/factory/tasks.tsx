import { useState } from "react";
import { Download, GitBranch } from "lucide-react";
import { apiBase } from "@/lib/api";
import { projectPath, dependencyLayers, displayTime, elapsed, human, laneFor, lanes, type Control, type FactoryRun, type FactoryTask } from "./types";
import styles from "./factory.module.css";

export function Status({ value }: { value: string }) {
  return <span className={styles.status} data-status={value}>{human(value)}</span>;
}

function Graph({ tasks, select }: { tasks: FactoryTask[]; select: (id: string) => void }) {
  const levels = dependencyLayers(tasks);
  const boxWidth = 174, boxHeight = 50, columnWidth = 224, rowHeight = 70, pad = 10;
  const positions = new Map<string, { x: number; y: number }>();
  levels.forEach((level, depth) => level.forEach((task, row) => positions.set(task.id, {
    x: pad + depth * columnWidth, y: pad + row * rowHeight,
  })));
  const width = pad * 2 + (levels.length - 1) * columnWidth + boxWidth;
  const height = pad * 2 + Math.max(...levels.map(tasks => tasks.length)) * rowHeight;
  return <details className={styles.graphPanel} open><summary><GitBranch size={15} />Dependency graph</summary>
    <div className={styles.graphScroll} role="region" aria-label="Task dependencies" tabIndex={0}>
      <div className={styles.graph} style={{ width, height }}>
        <svg width={width} height={height} aria-hidden="true"><defs><marker id="factory-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="var(--muted)" /></marker></defs>
          {tasks.flatMap(task => task.dependencies.map(id => {
            const from = positions.get(id), to = positions.get(task.id);
            if (!from || !to) return null;
            const x1 = from.x + boxWidth, y1 = from.y + boxHeight / 2, x2 = to.x - 2, y2 = to.y + boxHeight / 2, mid = (x1 + x2) / 2;
            return <path key={JSON.stringify([id, task.id])} d={`M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`} fill="none" stroke="var(--muted)" markerEnd="url(#factory-arrow)" />;
          }))}
        </svg>
        {tasks.map(task => { const pos = positions.get(task.id)!; return <button type="button" key={task.id} className={styles.node}
          style={{ left: pos.x, top: pos.y, width: boxWidth, height: boxHeight }} onClick={() => select(task.id)}
          aria-label={`${task.description}. Dependencies: ${task.dependencies.join(", ") || "none"}`}>
          <strong>{task.id}</strong><span>{human(task.role)}</span>
        </button>; })}
      </div>
    </div>
  </details>;
}

function TaskDetail({ task, run, busy, control }: {
  task: FactoryTask; run: FactoryRun; busy: boolean; control: (body: Control) => void;
}) {
  const latest = run.events.filter(event => event.task_id === task.id).at(-1);
  const files = task.result?.files ? Object.keys(task.result.files) : Array.isArray(task.files) ? task.files : Object.keys(task.files ?? {});
  const duration = elapsed(task.started_at, task.completed_at);
  const criteria = Array.isArray(task.acceptance) ? task.acceptance : task.acceptance ? [task.acceptance] : [];
  return <article className={`${styles.panel} ${styles.taskDetail}`} aria-label="Selected task">
    <div className={styles.sectionTitle}><h3>{task.description}</h3><Status value={task.status} /></div>
    <dl className={styles.details}>
      <div><dt>Task</dt><dd><code>{task.id}</code></dd></div>
      <div><dt>Specialist</dt><dd>{human(task.role)}{task.agent_id && <small>{task.agent_id}</small>}</dd></div>
      {task.model && <div><dt>Model</dt><dd>{task.model}</dd></div>}
      <div><dt>Depends on</dt><dd>{task.dependencies.join(", ") || "None"}</dd></div>
      {task.started_at && <div><dt>Started</dt><dd>{displayTime(task.started_at)}</dd></div>}
      {duration && <div><dt>Execution time</dt><dd>{duration}</dd></div>}
      {task.attempts !== undefined && <div><dt>Attempts</dt><dd>{task.attempts}</dd></div>}
    </dl>
    {!!criteria.length && <><h4>Acceptance criteria</h4><ul>{criteria.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
    {Boolean(task.paths?.length) && <p><strong>Owned paths</strong> {task.paths?.join(", ")}</p>}
    {latest && <p><strong>Latest activity</strong> {latest.content}</p>}
    {(task.summary || task.result?.summary) && <p><strong>Agent output</strong> {task.summary || task.result?.summary}</p>}
    {!!files.length && <p><strong>Files</strong> {files.join(", ")}</p>}
    {(task.commit || task.result?.commit) && <p><strong>Revision</strong> <code>{task.commit || task.result?.commit}</code></p>}
    {task.error && <p className={styles.error}>{task.error}</p>}
    {task.result?.issues?.map((issue, index) => <p key={index}>{issue}</p>)}
    <div className={styles.actions}>
      {["running", "pending", "blocked"].includes(task.status) && run.status === "running" &&
        <button className="secondary-button" disabled={busy} onClick={() => control({ action: "stop_task", task_id: task.id })}>Stop task</button>}
      {["failed", "blocked", "cancelled"].includes(task.status) && ["running", "failed", "blocked"].includes(run.status) &&
        !(run.status === "failed" && run.error?.startsWith("plan_")) &&
        <button className="secondary-button" disabled={busy} onClick={() => control({ action: "retry", task_id: task.id })}>Retry task</button>}
    </div>
  </article>;
}

export function TeamPanel({ run, busy, control }: { run: FactoryRun; busy: boolean; control: (body: Control) => void }) {
  const [selected, setSelected] = useState("");
  const task = run.tasks.find(item => item.id === selected);
  const grouped = lanes.map(lane => ({ lane, tasks: run.tasks.filter(item => laneFor(item.status) === lane) }));
  return <div className={styles.stack}>
    {run.tasks.length > 0 && <Graph tasks={run.tasks} select={setSelected} />}
    <section><h2>Task board</h2>
      {!run.tasks.length && <p className={styles.empty}>The task board will open when the main agent has produced a plan.</p>}
      <div className={styles.board}>{grouped.filter(group => group.tasks.length > 0).map(group => <div key={group.lane} className={styles.lane}>
        <h3>{group.lane}<span>{group.tasks.length}</span></h3>
        {group.tasks.map(item => <button key={item.id} aria-pressed={item.id === selected} onClick={() => setSelected(item.id)}>
          <strong>{item.description}</strong><small>{human(item.role)} · {item.id}</small>
        </button>)}
      </div>)}</div>
    </section>
    {task && <TaskDetail task={task} run={run} control={control} busy={busy} />}
    <section><h2>Agent dashboard</h2>
      {run.agents.length ? <div className={styles.agentGrid}>{[...run.agents].reverse().map(agent => {
        const assignment = run.tasks.find(item => item.id === agent.task_id);
        const latest = run.events.filter(event => event.from_agent === agent.id || event.to_agent === agent.id).at(-1);
        const duration = elapsed(agent.started_at, agent.completed_at || run.updated_at);
        return <article key={agent.id} className={styles.agentCard}>
          <div className={styles.sectionTitle}><strong>{human(agent.role)}</strong><Status value={agent.status} /></div>
          <small>{agent.id}</small>
          {assignment ? <button type="button" className={styles.assignment} onClick={() => setSelected(assignment.id)}>{assignment.description}</button> :
            <span>{agent.task_id.startsWith("__") ? human(agent.task_id.slice(2)) : agent.task_id}</span>}
          <small>{[agent.model, duration, `${agent.tokens} tokens`, `revision ${agent.revision}`].filter(Boolean).join(" · ")}</small>
          {latest && <small>{latest.content}</small>}
          {assignment?.agent_id === agent.id && (assignment.error || assignment.summary) && <p>{assignment.error || assignment.summary}</p>}
          {!!agent.paths.length && <details><summary>Patch · {agent.paths.length} {agent.paths.length === 1 ? "file" : "files"}</summary>
            <ul>{agent.paths.map(path => <li key={path}><code>{path}</code></li>)}</ul>
            {agent.workspace_hash && <small>SHA-256 <code>{agent.workspace_hash}</code></small>}
            {agent.workspace_hash && <a className="secondary-button" download href={`${apiBase}${projectPath(run.project_id)}/${encodeURIComponent(run.id)}/attempts/${encodeURIComponent(agent.id)}/patch`}><Download size={14} />Download patch</a>}
          </details>}
        </article>;
      })}</div> : <p className={styles.empty}>No specialist has been assigned yet.</p>}
    </section>
  </div>;
}
