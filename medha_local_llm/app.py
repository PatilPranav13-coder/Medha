"""Optional development server for Nivo's experimental from-scratch model."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from medha_local_llm.model import MedhaTransformer, load_checkpoint
from medha_local_llm.studio import Result, respond
from medha_local_llm.studio_model import Studio, load_studio
from medha_local_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).parent
CHECKPOINT = Path(os.getenv("MEDHA_EXPERIMENTAL_CHECKPOINT", ROOT / "checkpoints" / "medha.pt"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = FastAPI(title="Nivo Experimental Model")
model: MedhaTransformer | None = None
tokenizer: ByteBPETokenizer | None = None


class Turn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    history: list[Turn] = Field(default_factory=list, max_length=4)
    message: str = Field(min_length=1, max_length=2000)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)


def get_model() -> tuple[MedhaTransformer, ByteBPETokenizer]:
    global model, tokenizer
    if model is None or tokenizer is None:
        if not CHECKPOINT.exists():
            raise HTTPException(503, "No trained experimental checkpoint is installed.")
        try:
            model, tokenizer = load_checkpoint(CHECKPOINT, DEVICE)
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, "The experimental checkpoint could not be loaded.") from exc
    return model, tokenizer


@lru_cache(maxsize=1)
def get_skills(net: MedhaTransformer, filename: str) -> Studio:
    try:
        return load_studio(Path(filename), CHECKPOINT, net)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Cannot load the matching experimental skills.") from exc


def prompt_ids(request: ChatRequest, vocab: ByteBPETokenizer, limit: int) -> list[int]:
    messages = [{"role": "user", "content": request.message}]
    ids = vocab.encode_chat(messages, add_assistant_prompt=True)
    if len(ids) > limit:
        raise HTTPException(422, f"This model accepts at most {limit - 3} message tokens. Split this message.")
    # Keep a contiguous suffix of complete turns. Never truncate a user message.
    for turn in reversed(request.history):
        messages = [
            {"role": "user", "content": turn.question},
            {"role": "assistant", "content": turn.answer},
            *messages,
        ]
        expanded = vocab.encode_chat(messages, add_assistant_prompt=True)
        if len(expanded) > limit:
            break
        ids = expanded
    return ids


@app.get("/capabilities")
def capabilities() -> dict[str, bool]:
    return {"studio": bool(os.getenv("NIVO_SKILLS_CHECKPOINT"))}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.post("/chat")
def chat(request: ChatRequest) -> Result:
    net, vocab = get_model()
    filename = os.getenv("NIVO_SKILLS_CHECKPOINT")
    if filename:
        previous = request.history[-1] if request.history else None
        result = respond(
            get_skills(net, filename),
            request.message,
            previous.question if previous else "",
            previous.answer if previous else "",
        )
        if result:
            return result
    reserve = min(32, max(1, net.config.block_size // 4))
    prompt = prompt_ids(request, vocab, net.config.block_size - reserve)
    input_ids = torch.tensor([prompt], dtype=torch.long, device=DEVICE)
    generated = net.generate(
        input_ids,
        max_new_tokens=min(128, net.config.block_size - input_ids.shape[1]),
        temperature=request.temperature,
        top_p=request.top_p,
        eos_token_id=vocab.eos_token_id,
    )
    answer_tokens = generated[0, input_ids.shape[1] :].tolist()
    answer = vocab.decode(answer_tokens, skip_special_tokens=True).strip()
    return {"reply": answer or "I do not know enough to answer that reliably yet."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
