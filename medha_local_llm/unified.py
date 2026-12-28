"""One native Nivaru model with three independently sized decoder experts and a prompt router."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Sequence
import zlib

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import CHECKPOINT_VERSION, MedhaTransformer, ModelConfig
from .research_1b import research_config
from .research_1t import trillion_config
from .science_planner import SciencePlanner
from .tokenizer import ByteBPETokenizer

EXPERTS = ("small", "medium", "large")
FEATURES = 1024
FORMAT = "medha-prompt-routed-v1"
Dialogue = Sequence[dict[str, str]]


class ContextLimit(ValueError):
    """All mandatory prompt tokens and completion space must fit the selected model."""


def research_configs() -> dict[str, ModelConfig]:
    return {
        "small": ModelConfig(vocab_size=32768, block_size=4096, n_embed=768, n_layers=12,
                             n_heads=12, n_kv_heads=4, dropout=0.0),
        "medium": research_config(),
        "large": trillion_config(),
    }


def features(question: str) -> Tensor:
    # Routing happens before BPE. Existing checkpoints can retain different
    # tokenizers, embedding widths and output heads without mixing token IDs.
    words = re.findall(r"[^\W\d_]+|\d+|[^\s\w]", question.casefold())
    terms = words + [a + " " + b for a, b in zip(words, words[1:])]
    counts = Counter(zlib.crc32(term.encode("utf-8")) % FEATURES for term in terms)
    result = torch.zeros(FEATURES)
    for index, count in counts.items():
        result[index] = count
    return F.normalize(result, dim=0)


def token_prompt(tokenizer: ByteBPETokenizer, messages: Dialogue, limit: int) -> list[int]:
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("A routed request must end in a user message.")
    history = list(messages)
    start = 1 if history[0]["role"] == "system" else 0
    while True:
        ids = tokenizer.encode_chat(history, add_assistant_prompt=True)
        if len(ids) <= limit:
            return ids
        if len(history) <= start + 2:
            raise ContextLimit("The current question and instructions exceed the selected expert's context.")
        del history[start:start + 2]


class UnifiedMedha(nn.Module):
    def __init__(self, configs: dict[str, ModelConfig]) -> None:
        super().__init__()
        if set(configs) != set(EXPERTS):
            raise ValueError("All three named experts are required.")
        self.experts = nn.ModuleDict({name: MedhaTransformer(configs[name]) for name in EXPERTS})
        self.router = nn.Linear(FEATURES, len(EXPERTS))
        self.science_planner: SciencePlanner | None = None

    def checked_answer(self, question: str, draft: str) -> str:
        if self.science_planner is None:
            return draft
        if re.fullmatch(r"\s*(?:hi|hello|hey|help|what can you do)[?!. ]*", question, re.I):
            return "Hi! Give me an experimental observation or two measurements and the quantity you want to find."
        classification = re.fullmatch(r"\s*Score=(\d{1,6})\. Cutoff=(\d{1,6})\. Predict POS if score reaches cutoff, else NEG\.\s*",
                                      question, re.I)
        if classification:
            expected = "POS" if int(classification[1]) >= int(classification[2]) else "NEG"
            if draft.strip() == expected:
                return draft.strip()
        plan = self.science_planner.propose(question)
        if plan["accepted"] and plan.get("unit_check") == "arithmetic_verified":
            return plan["answer"] + "\n\nMedha checked the arithmetic and units."
        if (plan["accepted"] and plan["source"] == "learned_explanation" and len(question.split()) >= 8
                and min(plan["topic_score"], plan["form_score"]) >= .65):
            return plan["answer"] + "\n\nExperimental explanation from Nivaru’s trained science planner."
        return "I don’t know how to answer that reliably. My local training covers a limited set of measurement and experiment questions."

    def route(self, question: str) -> str:
        scores = self.router(features(question).to(self.router.weight))
        return EXPERTS[int(scores.argmax())]

    def prompt_for(self, messages: Dialogue, vocabs: dict[str, ByteBPETokenizer], reserve: int) -> tuple[str, Tensor]:
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("A routed request must end in a user message.")
        scores = self.router(features(messages[-1]["content"]).to(self.router.weight))
        best = None
        for index in scores.argsort(descending=True, stable=True).tolist():
            name = EXPERTS[index]
            expert = self.experts[name]
            ids = vocabs[name].encode_chat(messages, add_assistant_prompt=True)
            if len(ids) <= expert.config.block_size - reserve:
                return name, torch.tensor([ids], device=expert.token_embedding.weight.device)
            if best is not None:
                continue
            try:
                ids = token_prompt(vocabs[name], messages, expert.config.block_size - reserve)
            except ContextLimit:
                continue
            best = name, torch.tensor([ids], device=expert.token_embedding.weight.device)
        if best is not None:
            return best
        raise ContextLimit("The current question exceeds every expert's context.")

    def forward(self, messages: Dialogue, tokenizers: dict[str, ByteBPETokenizer]) -> tuple[str, Tensor]:
        name, prompt = self.prompt_for(messages, tokenizers, 0)
        return name, self.experts[name](prompt)[0]

    @torch.inference_mode()
    def reply(self, messages: Dialogue, tokenizers: dict[str, ByteBPETokenizer], limit: int = 64) -> tuple[str, str]:
        if not messages or limit < 1:
            raise ValueError("A prompt and a positive output limit are required.")
        name, prompt = self.prompt_for(messages, tokenizers, limit)
        model, tokenizer = self.experts[name], tokenizers[name]
        tokens = model.generate(prompt, max_new_tokens=limit, top_k=1, eos_token_id=tokenizer.eos_token_id)
        draft = tokenizer.decode(tokens[0, prompt.shape[1]:].tolist(), skip_special_tokens=True).strip()
        return name, self.checked_answer(messages[-1]["content"], draft)


def describe(configs: dict[str, ModelConfig] | None = None) -> dict:
    with torch.device("meta"):
        model = UnifiedMedha(configs or research_configs())
    sizes = {key: sum(p.numel() for p in expert.parameters()) for key, expert in model.experts.items()}
    router = sum(p.numel() for p in model.router.parameters())
    total = sum(p.numel() for p in model.parameters())
    return {"format": FORMAT, "experts": sizes, "router": router, "unique_parameters": total,
            "active_parameters_per_prompt": {key: size + router for key, size in sizes.items()},
            "bf16_weights_only_bytes": total * 2, "measurement": "architecture on metadata-only device"}


def _read(path: Path) -> dict:
    # Memory map local, trusted training artifacts. Reject executable pickle objects.
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def fit_router(model: UnifiedMedha, labels: list[tuple[str, str]]) -> None:
    if not labels or any(name not in EXPERTS or not q.strip() for q, name in labels):
        raise ValueError("Provide nonempty prompt/expert calibration records.")
    inputs = torch.stack([features(q) for q, _ in labels])
    targets = torch.tensor([EXPERTS.index(name) for _, name in labels])
    with torch.no_grad():
        model.router.weight.zero_()
        model.router.bias.zero_()
    optimizer = torch.optim.AdamW(model.router.parameters(), lr=.04)
    for _ in range(100):
        optimizer.zero_grad()
        loss = F.cross_entropy(model.router(inputs), targets)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def best_reference_expert(model: UnifiedMedha, vocabs: dict, messages: Dialogue, answer: str) -> str:
    # Score the same complete reference bytes under each native tokenizer.
    # Raw token means would favor the expert with longer token sequences.
    costs = []
    for name, expert in model.experts.items():
        vocab = vocabs[name]
        continuation = [*vocab.encode(answer), vocab.eos_token_id]
        try:
            ids = token_prompt(vocab, messages, expert.config.block_size - len(continuation) + 1)
        except ContextLimit:
            costs.append(float("inf"))
            continue
        sequence = torch.tensor([ids + continuation])
        logits = expert(sequence[:, :-1])[0][0, len(ids) - 1:]
        costs.append(float(F.cross_entropy(logits, sequence[0, len(ids):], reduction="sum")))
    if all(cost == float("inf") for cost in costs):
        raise ContextLimit("No expert can score the complete calibration case.")
    return EXPERTS[min(range(len(costs)), key=costs.__getitem__)]


def assemble(paths: dict[str, Path], calibration: Path, out: Path, prototype: bool = False,
             planner_path: Path | None = None) -> dict:
    if out.exists() or any(out.resolve() == path.resolve() for path in (*paths.values(), calibration)):
        raise ValueError("Choose a new output file distinct from the input artifacts.")
    states = {name: _read(paths[name]) for name in EXPERTS}
    if any(state.get("checkpoint_version") != CHECKPOINT_VERSION for state in states.values()):
        raise ValueError("Every input must be a native version-2 checkpoint.")
    configs = {name: ModelConfig(**state["config"]) for name, state in states.items()}
    if not prototype and configs != research_configs():
        raise ValueError("Research bundle requires the actual 100M, 1B and 1T architectures.")
    vocabs = {name: ByteBPETokenizer.from_state(state["tokenizer"]) for name, state in states.items()}
    if any(vocabs[n].vocab_size != configs[n].vocab_size for n in EXPERTS):
        raise ValueError("A tokenizer has the wrong vocabulary size for its expert.")
    with torch.device("meta"):
        model = UnifiedMedha(configs)
    model.router = nn.Linear(FEATURES, len(EXPERTS))
    for name, state in states.items():
        model.experts[name].load_state_dict(state["model"], assign=True, strict=True)
        if configs[name].tie_embeddings:
            model.experts[name].lm_head.weight = model.experts[name].token_embedding.weight
    model.eval()
    labels = []
    skipped = 0
    for line in calibration.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "expert" in row:
            labels.append((row["prompt"], row["expert"]))
        else:
            history = row["messages"]
            if len(history) < 2 or history[-1]["role"] != "assistant" or not history[-1]["content"]:
                raise ValueError("A measured calibration case needs a prompt and reference answer.")
            try:
                name = best_reference_expert(model, vocabs, history[:-1], history[-1]["content"])
            except ContextLimit:
                # No candidate could score the complete reference.
                skipped += 1
                continue
            labels.append((history[-2]["content"], name))
    fit_router(model, labels)
    payload = {"format": FORMAT, "profile": "local-prototype" if prototype else "100m-1b-1t",
               "configs": {n: asdict(c) for n, c in configs.items()},
               "tokenizers": {n: v.state() for n, v in vocabs.items()}, "state": model.state_dict(),
               "calibration_winners": dict(Counter(n for _, n in labels)), "excluded_for_context": skipped}
    if planner_path:
        planner_state = _read(planner_path)
        fingerprints = {}
        for name, path in paths.items():
            with path.open("rb") as stream:
                fingerprints[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if planner_state.get("checkpoint_sha256") not in fingerprints.values():
            raise ValueError("The science planner must match an included decoder checkpoint.")
        payload["science_planner"] = planner_state
        payload["decoder_sha256"] = fingerprints
    # Publish only a complete artifact. Keep the three input checkpoints untouched.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        os.link(tmp_path, out)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"profile": payload["profile"], "calibration_winners": payload["calibration_winners"],
            "excluded_for_context": skipped, **describe(configs)}


def load_unified(path: Path) -> tuple[UnifiedMedha, dict[str, ByteBPETokenizer], str]:
    payload = _read(path)
    if payload.get("format") != FORMAT:
        raise ValueError("Unrecognized unified model format.")
    configs = {n: ModelConfig(**c) for n, c in payload["configs"].items()}
    profile = payload["profile"]
    if profile not in {"local-prototype", "100m-1b-1t"} or profile == "100m-1b-1t" and configs != research_configs():
        raise ValueError("The declared profile disagrees with its model configurations.")
    vocabs = {n: ByteBPETokenizer.from_state(payload["tokenizers"][n]) for n in EXPERTS}
    if any(vocabs[n].vocab_size != configs[n].vocab_size for n in EXPERTS):
        raise ValueError("Tokenizer vocabulary mismatch.")
    with torch.device("meta"):
        model = UnifiedMedha(configs)
    model.load_state_dict(payload["state"], strict=True, assign=True)
    if "science_planner" in payload:
        if payload["science_planner"].get("checkpoint_sha256") not in payload.get("decoder_sha256", {}).values():
            raise ValueError("The bundled science planner has no paired decoder.")
        model.science_planner = SciencePlanner(payload["science_planner"])
    for name, expert in model.experts.items():
        if configs[name].tie_embeddings:
            expert.lm_head.weight = expert.token_embedding.weight
    return model.eval(), vocabs, profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe")
    build = commands.add_parser("assemble")
    for name in EXPERTS:
        build.add_argument("--" + name, type=Path, required=True)
    build.add_argument("--calibration", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--local-prototype", action="store_true")
    build.add_argument("--science-planner", type=Path)
    chat = commands.add_parser("chat")
    chat.add_argument("--checkpoint", type=Path, required=True)
    chat.add_argument("question")
    args = parser.parse_args()
    if args.command == "describe":
        result = describe()
    elif args.command == "assemble":
        result = assemble({name: getattr(args, name) for name in EXPERTS}, args.calibration, args.out,
                          args.local_prototype, args.science_planner)
    else:
        model, tokenizers, profile = load_unified(args.checkpoint)
        expert, answer = model.reply([{"role": "user", "content": args.question}], tokenizers)
        result = {"profile": profile, "expert": expert, "answer": answer}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
