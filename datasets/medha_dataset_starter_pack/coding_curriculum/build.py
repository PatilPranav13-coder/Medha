"""Replay the bundled, original fixtures and export Medha curriculum records."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
VERSION = "1.0.0"
LANGUAGES = {"python", "javascript", "cpp", "java"}
TASK_TYPES = {
    "code_generation": "code_generation",
    "code_understanding": "repository_explanation",
    "debugging": "debugging",
    "testing": "test_generation",
    "repository_engineering": "debugging",
    "agentic_coding": "debugging",
}
REPAIRS = {"repository_engineering", "agentic_coding"}
SOURCE = "medha-original-coding-curriculum"


def digest(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def provenance(task_id: str, text: str, split: str) -> dict:
    return {
        "source_dataset": SOURCE,
        "source_revision": "sha256:" + hashlib.sha256((ROOT / "cases.json").read_bytes()).hexdigest(),
        "source_split": split,
        "source_record_id": task_id,
        "source_file": "coding_curriculum/cases.json",
        "declared_license": "unknown",
        "underlying_license": "unknown",
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "pipeline_version": VERSION,
        "usage_status": "hold",
        "duplicate_cluster_id": task_id,
    }


def write_files(directory: Path, files: dict[str, str]) -> None:
    for name, contents in files.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts or not re.fullmatch(r"[\w./-]+", name):
            raise ValueError(f"invalid fixture path: {name}")
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")


def patch_for(base: dict[str, str], change: dict[str, str]) -> str:
    return "".join(
        line
        for name in sorted(change)
        for line in difflib.unified_diff(
            base.get(name, "").splitlines(keepends=True),
            change[name].splitlines(keepends=True),
            fromfile="a/" + name if name in base else "/dev/null",
            tofile="b/" + name,
        )
    )


def run(
    events: list[dict],
    directory: Path,
    argv: list[str],
    label: str,
    *,
    expected: int = 0,
    marker: str = "",
    stdin: str | None = None,
) -> None:
    actual = [sys.executable, *argv[1:]] if argv[0] == "python3" else argv
    env = {"PATH": os.pathsep.join(os.get_exec_path()),
           "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        actual, input=stdin, cwd=directory, capture_output=True, text=True, encoding="utf-8",
        timeout=30, env=env, check=False,
    )

    def clean(text: str) -> str:
        text = text.replace(str(directory), "<fixture>")
        return re.sub(r"(?m)^(Ran \d+ tests? in )\d+(?:\.\d+)?s$", r"\1<elapsed>", text)
    event = {
        "type": "command", "label": label, "argv": argv, "expected_exit_code": expected,
        "exit_code": result.returncode, "stdout": clean(result.stdout), "stderr": clean(result.stderr),
    }
    if stdin is not None:
        event["input_sha256"] = hashlib.sha256(stdin.encode("utf-8")).hexdigest()
    events.append(event)
    if result.returncode != expected or (marker and marker not in result.stdout + result.stderr):
        raise RuntimeError(f"{label}: unexpected verification result\n{json.dumps(event, indent=2)}")


def tests(
    events: list[dict], directory: Path, language: str, label: str, *, expected: int = 0, marker: str = "",
) -> None:
    if language == "python":
        argv = ["python3", "-B", "-m", "unittest", "-v", "test_task.py"]
    elif language == "javascript":
        argv = ["node", "test_task.cjs"]
    elif language == "cpp":
        run(events, directory, ["g++", "-std=c++17", "-Wall", "-Wextra", "-pedantic", "test_task.cpp", "-o", "check"],
            "compile C++ fixture")
        argv = ["./check"]
    elif language == "java":
        # Java 21 source-file mode uses the first class as the entry point.
        check = directory / "Check.java"
        check.write_text(check.read_text(encoding="utf-8") + (directory / "Lines.java").read_text(encoding="utf-8"),
                         encoding="utf-8")
        argv = ["java", "Check.java"]
    else:
        raise ValueError(f"unsupported language: {language}")
    run(events, directory, argv, label, expected=expected, marker=marker)


def replay(case: dict, patch: str) -> list[dict]:
    skill = case["skill"]
    events = []
    with tempfile.TemporaryDirectory(prefix="medha-curriculum-") as scratch:
        directory = Path(scratch)
        write_files(directory, case["base"] | case["tests"] | case["keep"])
        if skill == "agentic_coding":
            events.append({"type": "plan", "text": "Inspect the source, reproduce the failure, apply the patch, then rerun the regression and existing test."})
            run(events, directory, ["python3", "-c", "from pathlib import Path; import sys; print(Path(sys.argv[1]).read_text(), end='')",
                                    next(iter(case["change"]))], "inspect relevant source")
        if case["keep"]:
            run(events, directory, ["python3", "-B", "-m", "unittest", "-v", "test_existing.py"], "baseline existing behavior")
        if skill in REPAIRS | {"debugging"}:
            tests(events, directory, case["language"], "reproduce regression", expected=1,
                  marker=case.get("failure_marker", "AssertionError"))
        if patch:
            run(events, directory, ["git", "apply", "--check", "-"], "check proposed patch", stdin=patch)
            run(events, directory, ["git", "apply", "-"], "apply patch", stdin=patch)
            for name, text in case["change"].items():
                if (directory / name).read_text(encoding="utf-8") != text:
                    raise ValueError(f"patch did not reconstruct {name}")
        tests(events, directory, case["language"], "verify reference behavior")
        if case["keep"]:
            run(events, directory, ["python3", "-B", "-m", "unittest", "-v", "test_existing.py"], "preserve existing behavior")
        if case["negative"]:
            write_files(directory, case["negative"])
            tests(events, directory, case["language"], "reject seeded defective implementation", expected=1, marker="AssertionError")
    if skill == "agentic_coding":
        events.append({"type": "completion", "text": case["answer"], "verified": True})
    return events


def make_record(case: dict, patch: str, events: list[dict]) -> dict:
    context = "\n\n".join(f"--- {name} ---\n{text.rstrip()}" for name, text in sorted(case["base"].items()))
    prompt = case["prompt"] + ("\n\n" + context if context else "")
    if case["skill"] in REPAIRS | {"debugging"}:
        solution = patch.rstrip()
    else:
        solution = "\n\n".join(f"{name}\n```{case['language']}\n{text.rstrip()}\n```"
                                for name, text in sorted(case["change"].items()))
    answer = case["answer"] + ("\n\n" + solution if solution else "")
    return {
        "candidate_id": case["id"], "family_id": case["id"], "skill": case["skill"],
        "language": case["language"], "task_type": TASK_TYPES[case["skill"]],
        "dataset_split": case["split"], "prompt": prompt, "reference_answer": answer,
        "fixture": {"base_files": case["base"], "base_sha256": digest(case["base"]),
                    "test_files": case["tests"] | case["keep"], "solution_patch": patch,
                    "changed_files": sorted(case["change"]), "negative_files": case["negative"]},
        "verification": {"status": "passed", "runner": "bundled_fixture_replay", "events": events},
        "training_eligible": False, "human_reviewed": False, "synthetic": True,
        "provenance": provenance(case["id"], prompt + "\n" + answer, case["split"]),
    }


def validate_fixture_splits(spec: dict) -> None:
    entries = spec["cases"] + spec["pretraining"]
    ids = [entry["id"] for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("fixture IDs must be unique across stages and splits")
    groups: dict[str, str] = {}
    for entry in entries:
        split = entry.get("split", "candidate")
        text = [entry.get(key, "") for key in ("text", "prompt", "answer")]
        for key in ("base", "change", "tests", "keep", "negative"):
            text.extend(entry.get(key, {}).values())
        for content in text:
            if not content.strip():
                continue
            fingerprint = digest(content.strip())
            if groups.setdefault(fingerprint, split) != split:
                raise ValueError(f"fixture content crosses splits: {entry['id']}")


def build(output: Path) -> dict:
    spec = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    validate_fixture_splits(spec)
    rows: dict[str, list[dict]] = {name: [] for name in (
        "stage1_code_candidates", "stage2_instruction_candidates", "stage3_repository_candidates",
        "stage4_reference_trajectories", "public_smoke_evaluation",
    )}
    for entry in spec["pretraining"]:
        rows["stage1_code_candidates"].append({
            "schema_version": VERSION, "record_id": entry["id"], "text": entry["text"],
            "content_type": "code", "domain_tags": ["software_engineering"], "language": entry["language"],
            "source_metadata": {"fixture_path": entry["path"], "training_eligible": False},
            "provenance": provenance(entry["id"], entry["text"], "candidate"),
        })
    for case in spec["cases"]:
        skill = case["skill"]
        if skill not in TASK_TYPES or case["language"] not in LANGUAGES or case["split"] not in {"candidate", "public_eval"}:
            raise ValueError(f"invalid metadata: {case['id']}")
        patch = patch_for(case["base"], case["change"])
        record = make_record(case, patch, replay(case, patch))
        if skill == "agentic_coding":
            record["actor"] = "reference_replay"
        if case["split"] == "public_eval":
            key = "public_smoke_evaluation"
        elif skill == "agentic_coding":
            key = "stage4_reference_trajectories"
        elif skill == "repository_engineering":
            key = "stage3_repository_candidates"
        else:
            key = "stage2_instruction_candidates"
        rows[key].append(record)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in rows.items():
        serialized = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        (output / f"{name}.jsonl").write_text(serialized, encoding="utf-8")
    report = {
        "counts": {name: len(records) for name, records in rows.items()},
        "skills": {skill: sum(case["skill"] == skill for case in spec["cases"]) for skill in TASK_TYPES},
        "verified_exercises": len(spec["cases"]),
        "approved_training_records": 0,
        "medha_generated_trajectories": 0,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out), indent=2))


if __name__ == "__main__":
    main()
