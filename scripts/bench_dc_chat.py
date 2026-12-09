"""Compare the signed-in engineering route in two local checkouts on identical questions."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError

from scripts.loadtest import api, http_client, request

QUANTITIES = ("voltage", "current", "resistance", "power")
UNITS = ("V", "A", "Ω", "W")
# Independently specified answer keys. Each operating point yields all twelve
# two-input / one-unknown problems without calling the implementation under test.
POINTS = [
    (("4500 mV", "25 mA", "180 ohms", "112.5 mW"), (4.5, .025, 180., .1125)),
    (("2.5 volts", "4000 microamperes", ".625 kΩ", "10 milliwatts"), (2.5, .004, 625., .01)),
]
REFERENCE = re.compile(r"(?<![\w.])([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*"
                       r"([µμumknM]?[VAΩW]|(?i:(?:micro|milli|kilo|mega)?(?:volts?|amps?|amperes?|ohms?|watts?)))"
                       r"(?![\w/²³])")

# On Windows the venv executable can be a redirector. Let the actual server
# release its connections on pipe EOF before removing the temporary database.
SERVER = """
import sys, threading, torch, uvicorn
torch.manual_seed(20261209)
server = uvicorn.Server(uvicorn.Config("app.main:app", host="127.0.0.1", port=int(sys.argv[1]), access_log=False))
def watch_parent():
    sys.stdin.buffer.read()
    server.should_exit = True
threading.Thread(target=watch_parent, daemon=True).start()
server.run()
"""


def panel() -> list[tuple[str, float, str]]:
    rows = [("12 ohms and 2 amperes. Find voltage.", 24., "V")]
    for labels, values in POINTS:
        for first, second in itertools.combinations(range(4), 2):
            for target in range(4):
                if target in {first, second}:
                    continue
                name = QUANTITIES[target]
                prompt = (f"What is the {name} given {labels[first]} and {labels[second]}?"
                          if len(rows) % 2 else f"{labels[second]} and {labels[first]}. Calculate the {name}.")
                rows.append((prompt, values[target], UNITS[target]))
    return rows


def correct(answer: str, expected: float, unit: str) -> bool:
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return False
    # Accept a stated result in the opening or closing line. Never credit an
    # intermediate number or a value with missing or incompatible units.
    scales = {"n": 1e-9, "µ": 1e-6, "μ": 1e-6, "u": 1e-6, "micro": 1e-6,
              "m": 1e-3, "milli": 1e-3, "k": 1e3, "kilo": 1e3, "M": 1e6, "mega": 1e6}
    words = {"volt": "V", "amp": "A", "ampere": "A", "ohm": "Ω", "watt": "W"}
    for line in (lines[0], lines[-1]):
        matches = list(REFERENCE.finditer(line))
        if not matches or line[matches[-1].end():].strip(" .!*\u0060)"):
            continue
        value, raw = matches[-1].groups()
        if raw[-1] in UNITS:
            base, prefix = raw[-1], raw[:-1]
        else:
            word = raw.lower().removesuffix("s")
            suffix = next((name for name in words if word.endswith(name)), "")
            if not suffix:
                continue
            base, prefix = words[suffix], word.removesuffix(suffix)
        if base == unit and math.isclose(float(value) * scales.get(prefix, 1.), expected, rel_tol=1e-6):
            return True
    return False


def run(root: Path, checkpoint: Path) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="medha-dc-") as directory, socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
        reserve.close()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "backend"), str(root))),
                   OMP_NUM_THREADS="1", PYTHONUTF8="1", MEDHA_ENV="development",
                   MEDHA_AUTH_SECRET=secrets.token_urlsafe(48), MEDHA_STORAGE_DIR=directory,
                   MEDHA_DATABASE_URL=f"sqlite:///{Path(directory).as_posix()}/test.db",
                   MEDHA_COOKIE_SECURE="false", MEDHA_REGISTRATION_ENABLED="true", MEDHA_REQUIRE_CHAT="false",
                   MEDHA_AI_PROVIDER="native", MEDHA_NATIVE_CHECKPOINT=str(checkpoint), MEDHA_NATIVE_DEVICE="cpu",
                   MEDHA_MODEL_NAME="medha-native", MEDHA_MODELS="medha-native", MEDHA_NATIVE_MAX_TOKENS="64",
                   MEDHA_CHAT_REQUESTS_PER_USER_PER_MINUTE="120", MEDHA_EMBEDDING_MODEL="", MEDHA_OPENALEX_ENABLED="false")
        base = f"http://127.0.0.1:{port}"
        process = subprocess.Popen([sys.executable, "-c", SERVER, str(port)], cwd=root, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            client = http_client()
            deadline = time.monotonic() + 90
            while True:
                try:
                    notice = api(client, base + "/api/auth/consent-notice")
                    break
                except URLError:
                    if time.monotonic() >= deadline or process.poll() is not None:
                        raise RuntimeError("Disposable workspace failed to start.")
                    time.sleep(.2)
            api(client, base + "/api/auth/register", {"email": "dc-panel@example.org",
                "password": secrets.token_urlsafe(24), "consent": True, "consent_version": notice["version"]}, 201)
            rows = []
            for question, expected, unit in panel():
                thread = api(client, base + "/api/conversations", {"mode": "engineering"}, 201)
                path = f"{base}/api/conversations/{thread['id']}/messages"
                with client.open(request(path, {"content": question, "search_mode": "off"}), timeout=120) as response:
                    events = [json.loads(line[5:]) for line in response if line.startswith(b"data:")]
                messages = api(client, path)
                saved = len(messages) == 2 and bool(events and events[-1].get("message_id") == messages[-1]["id"])
                answer = messages[-1]["content"] if saved else ""
                rows.append({"question": question, "expected": expected, "unit": unit,
                             "saved": saved, "provider": messages[-1]["model_provider"] if saved else None,
                             "answer": answer, "correct": saved and correct(answer, expected, unit)})
            return rows
        finally:
            assert process.stdin is not None
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", default=Path.cwd(), type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        report = {"checkpoint_sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    for name, root in (("before", args.before), ("after", args.after)):
        records = run(root.resolve(strict=True), checkpoint)
        report[name] = records
        print(f"{name}: {sum(r['correct'] for r in records)}/{len(records)} correct, "
              f"{sum(r['saved'] for r in records)} saved", flush=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
