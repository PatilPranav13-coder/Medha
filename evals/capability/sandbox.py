"""Evaluate code in offline containers; parse SQL and markup in bounded helpers."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

MEMORY_LIMIT_BYTES = 256 * 1024 * 1024
TIME_LIMIT_SECONDS = 3.0
_FENCE = re.compile(r"^\s*```[\w+-]*\s*\n([\s\S]*?)\n```\s*$")
_PY_RUNNER = r'''import builtins, json, sys
payload = json.loads(sys.stdin.read())
source = payload["source"]
allowed = {"math", "re", "collections", "itertools", "functools", "statistics", "datetime", "json", "decimal", "fractions", "string"}
blocked = {"socket", "subprocess", "multiprocessing", "ctypes", "os", "sys", "importlib", "urllib", "http", "ssl", "ftplib", "pathlib", "shutil", "tempfile", "resource"}
real_import = builtins.__import__
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if root in blocked or root not in allowed:
        raise ImportError("module is outside the offline evaluation allowlist")
    return real_import(name, globals, locals, fromlist, level)
safe_builtins = dict(builtins.__dict__)
for key in ("open", "eval", "exec", "compile", "input", "breakpoint", "help", "print"):
    safe_builtins.pop(key, None)
safe_builtins["__import__"] = safe_import
namespace = {"__builtins__": safe_builtins, "__name__": "submission"}
exec(compile(source, "submission.py", "exec"), namespace, namespace)
function = namespace[payload["function"]]
results = [function(*arguments) for arguments in payload["args"]]
output = json.dumps(results, ensure_ascii=False, allow_nan=False)
if len(output.encode("utf-8")) > 65536: raise SystemExit(3)
sys.stdout.write(output)
'''

PYTHON_EVAL_IMAGE = "python:3.11.18-slim-bookworm"
_PY_CONTAINER_TIMEOUT = 8
_MAX_OUTPUT_BYTES = 65536


def _run_bounded_process(command: list[str], payload: str, timeout: float) -> tuple[int, str]:
    """Bound the Docker client's output as it arrives, including hostile writes.

    A container memory cap does not cap bytes sent to the host stdout pipe. Read
    a fixed amount and kill the client if exceeded; the caller removes its worker.
    Only trusted worker launch commands may be passed to this helper.
    """
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
    chunks: list[bytes] = []
    overflow = threading.Event()

    def read_output() -> None:
        assert process.stdout is not None
        size = 0
        while True:
            chunk = process.stdout.read(8192)
            if not chunk:
                return
            size += len(chunk)
            if size > _MAX_OUTPUT_BYTES:
                overflow.set()
                process.kill()
                return
            chunks.append(chunk)

    def write_input() -> None:
        assert process.stdin is not None
        try:
            process.stdin.write(payload.encode("utf-8"))
            process.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    reader = threading.Thread(target=read_output, daemon=True)
    writer = threading.Thread(target=write_input, daemon=True)
    reader.start()
    writer.start()
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)
        code = 124
    reader.join(timeout=1)
    writer.join(timeout=1)
    if not reader.is_alive() and process.stdout is not None:
        process.stdout.close()
    if overflow.is_set():
        return 126, ""
    if reader.is_alive() or writer.is_alive():
        return 124, ""
    return code, b"".join(chunks).decode("utf-8", errors="replace")


def _run_python_container(payload: str) -> tuple[int, str]:
    docker = shutil.which("docker")
    if docker is None:
        return 125, ""
    name = f"medha-py-{uuid.uuid4().hex}"
    command = [
        docker, "run", "--rm", "--interactive", "--name", name, "--pull=never",
        "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=24", "--memory=256m",
        "--memory-swap=256m", "--cpus=1", "--ulimit", "cpu=4:4",
        "--ulimit", "core=0:0", "--entrypoint=python", PYTHON_EVAL_IMAGE,
        "-I", "-S", "-B", "-c", _PY_RUNNER,
    ]
    try:
        result = _run_bounded_process(command, payload, _PY_CONTAINER_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        result = (125, "")
    if result[0] != 0:
        # Client termination alone need not terminate the container. Clean up on
        # every unsuccessful exit, including timeout, unavailable daemon, or cap.
        try:
            subprocess.run([docker, "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=3, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return result


def strip_code_fence(text: str) -> str:
    match = _FENCE.fullmatch(text)
    return match.group(1) if match else text.strip()


def _posix_limits() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (int(TIME_LIMIT_SECONDS) + 1, int(TIME_LIMIT_SECONDS) + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024 * 1024, 2 * 1024 * 1024))


def _run_process(command: list[str], cwd: str, input_text: str, timeout: float = TIME_LIMIT_SECONDS) -> tuple[int, str]:
    worker_env = {"PATH": os.environ.get("PATH", "")}
    if os.name == "nt":
        # Windows resolves system DLLs and providers through this directory.
        worker_env["SystemRoot"] = os.environ["SystemRoot"]
    kwargs: dict[str, Any] = {
        "cwd": cwd, "stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL,
        "text": True, "encoding": "utf-8", "errors": "replace", "env": worker_env,
    }
    if os.name == "posix":
        kwargs["preexec_fn"] = _posix_limits
    elif os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process: subprocess.Popen | None = None
    try:
        process = subprocess.Popen(command, **kwargs)
        job_handle = _assign_windows_job(process) if os.name == "nt" else None
        try:
            output, _ = process.communicate(input_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return 124, ""
        finally:
            if job_handle is not None:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(job_handle)
    except (OSError, RuntimeError):
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate()
        return 124, ""
    return process.returncode, output[:100_000]


def _assign_windows_job(process: subprocess.Popen) -> int:
    """Apply a per-process memory cap so a generated snippet cannot exhaust the host."""
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits), ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.windll.kernel32
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise RuntimeError("Could not create a resource-limited evaluation job.")
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x0100 | 0x2000  # process memory cap and kill on job close
    limits.ProcessMemoryLimit = MEMORY_LIMIT_BYTES
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        kernel.CloseHandle(job)
        raise RuntimeError("Could not set evaluation process limits.")
    if not kernel.AssignProcessToJobObject(job, wintypes.HANDLE(int(process._handle))):
        kernel.CloseHandle(job)
        process.kill()
        raise RuntimeError("Could not apply evaluation process limits.")
    return int(job)


def run_python_tests(source: str, function: str, tests: list[list[Any]]) -> tuple[bool, str]:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", function):
        return False, "invalid Python function name"
    try:
        if not tests or any(not isinstance(case, (list, tuple)) or not case for case in tests):
            return False, "invalid Python task cases"
        # Expected answers stay in the parent, inaccessible to candidate code.
        payload = json.dumps({"source": strip_code_fence(source), "function": function,
                              "args": [case[:-1] for case in tests]}, ensure_ascii=False, allow_nan=False)
        if len(payload.encode("utf-8")) > 512 * 1024:
            return False, "Python fixture exceeds the input limit"
        code, output = _run_python_container(payload)
        if code == 125:
            return False, "Python worker unavailable: Docker and the local pinned Python image are required"
        if code != 0:
            return False, f"Python worker failed with status {code} (timeout, resource limit, or blocked capability)"
        if len(output.encode("utf-8")) > _MAX_OUTPUT_BYTES:
            return False, "Python worker output exceeds the limit"
        actual = json.loads(output)
        expected = [case[-1] for case in tests]
        return (actual == expected, "" if actual == expected else "hidden Python cases did not match")
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False, "invalid Python task or output"


JS_EVAL_IMAGE = "node:24.22.3-bookworm-slim"
_JS_CONTAINER_TIMEOUT = 8
_JS_RUNNER = r'''const vm = require("node:vm"), fs = require("node:fs");
const { source, name, args } = JSON.parse(fs.readFileSync(0, "utf8"));
try {
  const data = JSON.stringify(JSON.stringify(args));
  const code = source + "\n;JSON.stringify(JSON.parse(" + data + ").map(c => " + name + "(...c)))";
  const result = vm.runInNewContext(code, Object.create(null), {
    timeout: 700, microtaskMode: "afterEvaluate", codeGeneration: {strings: false, wasm: false}
  });
  if (typeof result !== "string" || Buffer.byteLength(result) > 65536) process.exit(3);
  process.stdout.write(result);
} catch { process.exit(2); }
'''


def _run_javascript_container(payload: str) -> tuple[int, str]:
    docker = shutil.which("docker")
    if docker is None:
        return 125, ""
    name = f"medha-js-{uuid.uuid4().hex}"
    # Apply the same memory budget to committed RAM + swap instead of applying
    # a virtual-address limit to V8's startup reservations.
    command = [
        docker, "run", "--rm", "--interactive", "--name", name, "--pull=never",
        "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=24", "--memory=256m",
        "--memory-swap=256m", "--cpus=1", "--ulimit", "cpu=4:4",
        "--ulimit", "core=0:0", "--entrypoint=node", JS_EVAL_IMAGE,
        "--jitless", "--max-old-space-size=64", "--v8-pool-size=1", "-e", _JS_RUNNER,
    ]
    try:
        done = subprocess.run(
            command, input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", timeout=_JS_CONTAINER_TIMEOUT, check=False,
        )
        return done.returncode, done.stdout
    except subprocess.TimeoutExpired:
        # Killing the Docker client alone does not guarantee that the worker stops.
        try:
            subprocess.run([docker, "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=3, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return 124, ""
    except OSError:
        return 125, ""


def run_javascript_tests(source: str, function: str, tests: list[list[Any]]) -> tuple[bool, str]:
    if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", function):
        return False, "invalid JavaScript function name"
    try:
        # The child never receives the expected answers.
        payload = json.dumps({"source": strip_code_fence(source), "name": function,
                              "args": [case[:-1] for case in tests]}, allow_nan=False)
        if len(payload) > 512 * 1024:
            return False, "JavaScript fixture exceeds the input limit"
        code, output = _run_javascript_container(payload)
        if code == 125:
            return False, "JavaScript worker unavailable: Docker and the local pinned Node image are required"
        if code != 0:
            return False, f"JavaScript subprocess failed with status {code} (timeout, resource limit, or blocked capability)"
        actual = json.loads(output)
        expected = [case[-1] for case in tests]
        return (actual == expected, "" if actual == expected else "hidden JavaScript cases did not match")
    except (ValueError, TypeError):
        return False, "invalid JavaScript task or output"


def run_sql_tests(query: str, tables: list, expected_rows: list) -> tuple[bool, str]:
    query = strip_code_fence(query).rstrip().rstrip(";")
    runner = r'''import json, sqlite3, sys
payload=json.loads(sys.stdin.read()); db=sqlite3.connect(":memory:"); db.enable_load_extension(False)
try:
 for name, columns, rows in payload["tables"]:
  db.execute("CREATE TABLE " + name + " (" + columns + ")")
  if rows: db.executemany("INSERT INTO " + name + " VALUES (" + ",".join("?" for _ in rows[0]) + ")", rows)
 allowed={sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
 db.set_authorizer(lambda action,*args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
 db.set_progress_handler(lambda: 1,100000)
 actual=db.execute(payload["query"]).fetchall()
 sys.stdout.write(json.dumps(actual == [tuple(row) for row in payload["expected"]]))
except Exception: sys.stdout.write("false")
finally: db.close()
'''
    try:
        with tempfile.TemporaryDirectory(prefix="medha-eval-sql-") as directory:
            Path(directory, "runner.py").write_text(runner, encoding="utf-8")
            payload = json.dumps({"query": query, "tables": tables, "expected": expected_rows})
            code, output = _run_process([sys.executable, "-I", "-S", "runner.py"], directory, payload)
        passed = code == 0 and json.loads(output) is True
        return passed, "" if passed else "SQL fixture failed, timed out, or attempted a blocked database operation"
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False, "invalid SQL task or checker output"


def run_markup_tests(source: str, language: str, task: dict) -> tuple[bool, str]:
    source = strip_code_fence(source)
    runner = r'''import json,re,sys
from html.parser import HTMLParser
payload=json.loads(sys.stdin.read()); source=payload["source"]
if payload["language"] == "html":
 class Facts(HTMLParser):
  def __init__(self): super().__init__(convert_charrefs=True); self.tags=[]; self.attrs=[]; self.text=[]
  def handle_starttag(self,tag,attrs): self.tags.append(tag.lower()); self.attrs.extend((key.lower(),value or "") for key,value in attrs)
  def handle_data(self,data): self.text.append(data)
 facts=Facts()
 try: facts.feed(source); facts.close()
 except Exception: sys.stdout.write("false"); raise SystemExit
 checks=payload["task"]["checks"]
 attrs_ok=all(any(name==key and value.casefold()==expected.casefold() for name,value in facts.attrs) for key,expected in checks.get("attrs",{}).items())
 text=" ".join(facts.text).casefold()
 ok=all(tag in facts.tags for tag in checks.get("tags",[])) and attrs_ok and all(term.casefold() in text for term in checks.get("text",[]))
else:
 css=re.sub(r"/\*[\s\S]*?\*/","",source).casefold(); ok=True
 for selector,prop,value in payload["task"].get("rules",[]):
  if selector.startswith("@"):
   ok=ok and selector.casefold() in css and prop.casefold() in css and value.casefold() in css; continue
  blocks=re.findall(re.escape(selector.casefold())+r"\s*\{([^}]*)\}",css)
  ok=ok and bool(blocks) and any(re.search(r"(?:^|;)\s*"+re.escape(prop.casefold())+r"\s*:\s*[^;]*"+re.escape(value.casefold()),block) for block in blocks)
sys.stdout.write(json.dumps(bool(ok)))
'''
    try:
        with tempfile.TemporaryDirectory(prefix="medha-eval-markup-") as directory:
            Path(directory, "runner.py").write_text(runner, encoding="utf-8")
            payload = json.dumps({"source": source, "language": language, "task": task}, ensure_ascii=False)
            code, output = _run_process([sys.executable, "-I", "-S", "runner.py"], directory, payload)
        passed = code == 0 and json.loads(output) is True
        return passed, "" if passed else "markup checker failed, timed out, or structure was missing"
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False, "invalid markup task or checker output"


def run_code_tests(task: dict, answer: str) -> tuple[bool, str]:
    language = task.get("language")
    if language == "python":
        return run_python_tests(answer, task["function"], task["tests"])
    if language == "javascript":
        return run_javascript_tests(answer, task["function"], task["tests"])
    if language == "sql":
        return run_sql_tests(answer, task["setup"], task["expected_rows"])
    if language in {"html", "css"}:
        return run_markup_tests(answer, language, task)
    return False, "unsupported code language"
