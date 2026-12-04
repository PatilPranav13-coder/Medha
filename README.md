# Medha AI

Medha is a public-beta research and coding assistant for students and engineers. It can stream chat from an operator-selected local OpenAI-compatible model, search the web and attach citations, and answer questions from user-selected TXT, Markdown, CSV, and text-based PDF files. Users can explicitly save and manage memories.

Every assistant response is labelled AI-generated and may be wrong. Web search and file citations help verify claims but do not guarantee completeness. The bundled 2.7M-parameter from-scratch model is experimental and is not suitable as the production brain. The production model has not yet been selected or capability-tested; see [the model card](docs/MODEL_CARD.md).

## Local quickstart

Requirements: Python 3.11+, Git, and a local Ollama, llama.cpp, vLLM, or other OpenAI-compatible endpoint. Docker and Docker Compose are needed only for the container stack.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

For local development, set environment variables in the current PowerShell session and start the app with the stub brain:

```powershell
$env:MEDHA_BRAIN_PROVIDER = "stub"
$env:MEDHA_COOKIE_SECURE = "false"
$env:MEDHA_BOOTSTRAP_INVITE_CODE = "local-invite"
.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` and create an account with invite code `local-invite`. Use `MEDHA_COOKIE_SECURE=false` only for local HTTP development. The defaults use `instance/medha.sqlite3` and `instance/uploads/` outside the web root. For a real model, set `MEDHA_BRAIN_PROVIDER=openai_compat`, `MEDHA_BRAIN_BASE_URL`, and `MEDHA_BRAIN_MODEL`; no model weights are bundled or fetched by Medha.

## First operator and beta invites

For a fresh local database, create a bootstrap invite in `.env`, sign up, then promote the first account with its ID from `users list`:

```powershell
.venv\Scripts\python.exe -m medha_admin users list
.venv\Scripts\python.exe -m medha_admin users role <user-id> admin
.venv\Scripts\python.exe -m medha_admin invite --max-uses 1 --expires-in-days 7
```

The generated invite code is shown once in terminal output. Treat it as a credential and share it through a private channel. The database stores only its hash. Use `python -m medha_admin --help` for account management, feedback review, runtime flags, invites, and aggregate metrics. In Docker, prefix commands with `docker compose exec app`.

## Run checks

```powershell
.venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py" -v
.venv\Scripts\python.exe -m unittest discover -s websearch -p "test_*.py" -v
.venv\Scripts\python.exe -m unittest discover -s safety -p "test_*.py" -v
.venv\Scripts\python.exe -m unittest discover -s evals\redteam -p "test_*.py" -v
.venv\Scripts\python.exe -m unittest discover -s evals\capability -p "test_*.py" -v
```

The model tests also require CPU PyTorch:

```powershell
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m unittest discover -s medha_local_llm\tests -v
```

For Docker, copy `.env.example` to `.env`, set the domain and selected model, then follow [the deployment guide](docs/DEPLOY.md). Operations are in [the runbook](docs/RUNBOOK.md); launch gates and owner actions are in [the checklist](docs/LAUNCH_CHECKLIST.md).
