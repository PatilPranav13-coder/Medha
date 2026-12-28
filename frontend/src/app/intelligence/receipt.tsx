import { contextBreakdown, verificationSummary, type Receipt } from "@/lib/intelligence";
import { platformNames } from "../factory/types";
import styles from "./intelligence.module.css";

export const readable = (value: string) => value.replaceAll("_", " ");
export const workflows: Record<Receipt["workflow"], string> = {
  chat: "Chat", code: "Coding", research: "Research", factory: "App Developer",
  engineering: "Engineering calculation", simulation: "Scientific simulation",
  training: "Model training", os: "Operating system development", robotics: "Robotics", aerospace: "Aerospace",
};

export function reasonText(reason: string) {
  switch (reason) {
    case "project_required": return "Choose a project for this workflow. You can create one in the workspace.";
    case "choose_lab_tool_and_inputs": return "Choose a Lab calculation and review its inputs before planning.";
    case "tool_intent_mismatch": return "The Lab calculation does not match the request. Change the calculation or select None.";
    case "invalid_lab_inputs": return "Check the Lab measurements, units and allowed ranges.";
    case "budget_exhausted": return "The estimated usage exceeds the available budget.";
    case "context_limit": return "The request is too long for the available models. Shorten it and preview again.";
    case "no_eligible_profile": return "No available model meets this workflow’s requirements and your account permissions.";
    case "chat_model_unavailable": return "No chat model is available in this workspace.";
    case "insufficient_evidence": return "No citations matched saved sources. Try adding project documents or enabling public search.";
    case "preview_changed": return "The workflow changed after preview. Review a new plan before continuing.";
    default: return readable(reason);
  }
}

function List({ title, items }: { title: string; items: string[] }) {
  return items.length > 0 && <section><h3>{title}</h3>
    <ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul>
  </section>;
}

export function Plan({ receipt }: { receipt: Receipt }) {
  const { task, model_profile, provider, context, platforms } = receipt;
  const breakdown = contextBreakdown(context);
  const modelFree = provider === "lab" || provider === "extractive" || provider === "safety" || provider === "memory";
  return <>
    <dl className={styles.facts}>
      <div><dt>Model profile</dt><dd>{model_profile ?? (modelFree ? "No chat model required" : "None selected")}</dd></div>
      {receipt.classifier_profile && <div><dt>Task review model</dt><dd>{receipt.classifier_profile}</dd></div>}
      {provider && <div><dt>Provider</dt><dd>{provider}</dd></div>}
      {receipt.workflow === "factory" && <div><dt>Platforms</dt><dd>{platforms.map(id => platformNames[id]).join(", ")}</dd></div>}
      {receipt.tool_id && <div><dt>Lab tool</dt><dd>{readable(receipt.tool_id)}</dd></div>}
      <div><dt>Risk</dt><dd>{readable(task.risk)}</dd></div>
      <div><dt>Complexity</dt><dd>{readable(task.complexity)}</dd></div>
    </dl>
    {receipt.plan.length > 0 && <section><h3>Plan</h3>
      <ol className={styles.steps}>{receipt.plan.map((step, i) => <li key={i}>{step}</li>)}</ol>
    </section>}
    <details className={styles.more}>
      <summary>Requirements and context</summary>
      <dl className={styles.facts}>
        <div><dt>Intent</dt><dd>{readable(task.intent)}</dd></div>
        <div><dt>Capabilities</dt><dd>{task.capabilities.map(readable).join(", ")}</dd></div>
        <div><dt>Memory references</dt><dd>{context.memory_ids.length}</dd></div>
        <div><dt>Document references</dt><dd>{context.document_ids.length}</dd></div>
      </dl>
      <List title={breakdown.title} items={breakdown.rows} />
      {context.stage === "preview" && breakdown.rows.length > 0 &&
        <p className={styles.hint}>Nivaru checks access and available space again when the task runs.</p>}
      {Boolean(context.budget) && breakdown.cost > 0 &&
        <p className={styles.hint}>Estimated context use {breakdown.cost} of {context.budget} units. Billing uses the model’s own token counts.</p>}
      {!!context.conflicts && <p className={styles.hint}>Conflicting memory labels found · {context.conflicts}.
        Project notes take priority, followed by the most recent value. Review saved memories in the workspace.</p>}
      <List title="Requirements" items={task.requirements} />
      <List title="Constraints" items={task.constraints} />
      <List title="Acceptance criteria" items={task.acceptance_criteria} />
      <p className={styles.hint}>Plan version {receipt.planning_version}</p>
    </details>
  </>;
}

export function Outcome({ receipt }: { receipt: Receipt }) {
  const { usage, verification: evidence } = receipt;
  return <>
    {receipt.answer && <section><h3>Answer</h3><p className={styles.answer}>{receipt.answer}</p></section>}
    <section><h3>Verification</h3>
      <p>{verificationSummary(evidence)}</p>
      {evidence.source_numbers.length > 0 && <p>Sources {evidence.source_numbers.map(n => "[" + n + "]").join(" ")}</p>}
      {evidence.checks !== null && <p>Recorded checks · {evidence.checks}</p>}
    </section>
    <details className={styles.more}><summary>Usage and evidence</summary>
      <dl className={styles.facts}>
        <div><dt>Input tokens</dt><dd>{usage.input_tokens ?? "Unavailable"}</dd></div>
        <div><dt>Output tokens</dt><dd>{usage.output_tokens ?? "Unavailable"}</dd></div>
        <div><dt>Charged tokens</dt><dd>{usage.charged_tokens ?? "Unavailable"}</dd></div>
        <div><dt>Estimated cost</dt><dd>{usage.estimated_cost_usd === null ? "Unavailable" : "USD " + usage.estimated_cost_usd}</dd></div>
        <div><dt>Gateway calls</dt><dd>{usage.gateway_calls}</dd></div>
        <div><dt>Tools</dt><dd>{usage.tools.map(readable).join(", ") || "None recorded"}</dd></div>
        {Object.entries({
          "Evidence type": evidence.kind, "Run state": evidence.run_state, "Message ID": evidence.message_id,
          "Input hash": evidence.input_hash, "Result hash": evidence.result_hash,
        }).map(([label, value]) => value && <div key={label}><dt>{label}</dt><dd><code>{value}</code></dd></div>)}
      </dl>
    </details>
  </>;
}
