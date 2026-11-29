"""Deterministic transcript replay: no provider, tools, approvals or fresh claims."""
from __future__ import annotations

import argparse
import json

from sqlalchemy import select

from app.agent.models import AgentStep
from app.agent.context import validate_compaction
from app.agent.context_store import get_content
from app.agent.service import canonical, clean, content_hash, owned_run, public_data
from app.core.config import settings
from app.db import SessionLocal


def replay_run(db, user_id: str, run_id: str) -> dict:
    run = owned_run(db, user_id, run_id)
    trace = []
    messages = []
    pending = []
    # Replay the recorded decisions/observations through a pure reducer. It must
    # never instantiate a provider, tool runtime, queue worker or verifier.
    from app.agent.worker import untrusted_result
    for step in db.scalars(select(AgentStep).where(AgentStep.run_id == run_id).order_by(AgentStep.sequence)):
        if step.status == "completed" and content_hash(step.data) != step.output_hash:
            raise ValueError("replay_integrity_error")
        trace.append({"sequence": step.sequence, "type": step.type, "status": step.status,
                      "output_hash": step.output_hash, "output": public_data(step.data)})
        if step.status != "completed":
            continue
        if step.type == "verification":
            if step.data.get("purpose") == "tool_request":
                if pending:
                    raise ValueError("replay_integrity_error")
                pending = [step.data["call"]]
                messages.append(step.data["message"])
            if "repair_feedback" in step.data:
                if pending:
                    raise ValueError("replay_integrity_error")
                messages.append(step.data["repair_feedback"])
            continue
        if step.type == "model_call" and step.data.get("purpose") == "compaction":
            state = step.data.get("compaction")
            if state:
                if pending or state["history_hash"] != content_hash(messages):
                    raise ValueError("replay_integrity_error")
                validate_compaction(state["summary"], goal=run.goal, evidence_ids=state["evidence_ids"])
                messages = state["recent_messages"]
            continue
        if step.type == "model_call" and not step.data.get("error"):
            if pending:
                raise ValueError("replay_integrity_error")
            output = step.data
            message = {"role": "assistant", "content": output.get("text", "")}
            pending = list(output.get("tool_calls", []))
            if pending:
                message["tool_calls"] = [{"id": call["id"], "type": "function", "function": {
                    "name": call["name"], "arguments": canonical(call["arguments"])
                    if isinstance(call["arguments"], dict) else call["arguments"]}} for call in pending]
            if output.get("provider_state"):
                message["provider_state"] = output["provider_state"]
            messages.append(message)
        elif step.type == "tool_call":
            if not pending or not ({"result", "result_reference"} & step.data.keys()):
                raise ValueError("replay_integrity_error")
            if "result_reference" in step.data:
                # Check the referenced full transcript too, without running a tool.
                offset, fragments = 0, []
                while True:
                    part = get_content(db, user_id, run_id, step.data["result_reference"], offset)
                    fragments.append(part["text"])
                    offset = part["next_offset"]
                    if not part["truncated"]:
                        break
                json.loads("".join(fragments))
            call = pending.pop(0)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": untrusted_result(call["name"], step.data.get("context_result", step.data.get("result")))})
    if run.state == "succeeded" and messages != run.checkpoint.get("messages", []):
        raise ValueError("replay_integrity_error")
    if isinstance(run.final_report, dict) and run.final_report.get("verification", {}).get("status") == "verified":
        from app.agent.verify.engine import context_for
        from app.agent.verify.records import summary
        verified = summary(db, run, context_for(db, run), run.checkpoint.get("repairs", 0))
        if verified["status"] != "verified" or verified != run.final_report["verification"]:
            raise ValueError("replay_verification_integrity_error")
    return clean(db, {"run_id": run.id, "state": run.state, "trace": trace, "report": run.final_report,
            "messages": public_data(messages), "transcript_hash": content_hash(messages),
            "replay": True, "notice": "Recorded observations only; no tools, models or new verification executed."})


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay an owner's recorded run without side effects.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--user-id", required=True)
    args = parser.parse_args()
    if not settings.agent_enabled:
        raise SystemExit("Agent feature is disabled.")
    try:
        with SessionLocal() as db:
            result = replay_run(db, args.user_id, args.run)
    except ValueError:
        raise SystemExit("Run unavailable or replay integrity check failed.") from None
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
