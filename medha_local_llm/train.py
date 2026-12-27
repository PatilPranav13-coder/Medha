"""Train Nivo's experimental model from trusted, local chat examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.numeric_copy import aligned_loss, decimal_ids
from medha_local_llm.tokenizer import ByteBPETokenizer, TOKENIZER_VERSION, TOKENIZER_VERSIONS
from medha_local_llm.tokenizer_corpus import add_balance_argument, load_corpus

ROOT = Path(__file__).parent
Conversation = list[dict[str, str]]


def parse_conversations(text: str) -> list[Conversation]:
    """Read complete, alternating User:/Nivo: pairs, one message per line."""
    conversations: list[Conversation] = []
    pending_user: str | None = None
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if pending_user is None:
            prefix = "User: "
        else:
            prefix = "Medha: " if line.startswith("Medha: ") else "Nivo: "
        content = line.removeprefix(prefix).strip()
        if not line.startswith(prefix) or not content:
            raise ValueError(f"Line {line_no} must contain a nonempty {prefix.strip()} message.")
        if pending_user is None:
            pending_user = content
        else:
            conversations.append([
                {"role": "user", "content": pending_user},
                {"role": "assistant", "content": content},
            ])
            pending_user = None
    if pending_user is not None or not conversations:
        raise ValueError("The corpus must contain complete User:/Nivo: training pairs.")
    return conversations


def _validate_chat(messages: Conversation) -> None:
    # Only an explicit role from the authored dataset can make a turn scorable.
    # Never infer roles by inspecting text, which could contain quoted delimiters.
    allowed = {"system", "user"}
    for message in messages:
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise ValueError("Expected role and content fields in every message.")
        role, content = message.get("role"), message.get("content")
        if not isinstance(role, str) or role not in allowed or not isinstance(content, str) or not content.strip():
            raise ValueError("Invalid chat turn order, unsupported role or empty message.")
        if role == "system":
            allowed = {"user"}
        elif role == "tool_call":
            allowed = {"tool", "tool_result"}
        elif role == "assistant":
            allowed = {"user", "tool_call"}
        else:
            allowed = {"assistant", "tool_call"}
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Each chat example must end in an assistant response.")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON fields.")
    return values


def parse_jsonl(text: str) -> list[Conversation]:
    """Load explicitly authored training transcripts. Tool calls are inert data."""
    examples: list[Conversation] = []
    for line_no, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            if not isinstance(row, dict) or set(row) != {"messages"} or not isinstance(row["messages"], list):
                raise ValueError("Expected a messages list.")
            _validate_chat(row["messages"])
        except ValueError as exc:
            raise ValueError(f"Invalid chat example on line {line_no}.") from exc
        examples.append(row["messages"])
    if not examples:
        raise ValueError("Expected at least one chat example.")
    return examples


def chat_batch(
    tokenizer: ByteBPETokenizer, conversations: Sequence[Conversation], block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build separate rows for each chat with supervision aligned to next-token targets."""
    if not conversations:
        raise ValueError("Expected at least one chat example.")
    for messages in conversations:
        _validate_chat(messages)
    rows = []
    for index, (ids, mask) in enumerate(tokenizer.encode_training_chats(conversations), 1):
        if len(ids) - 1 > block_size:
            raise ValueError(f"Chat example {index} needs --block-size >= {len(ids) - 1}.")
        rows.append((ids, mask))

    width = max(len(mask) for _, mask in rows)
    inputs = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
    targets = torch.full_like(inputs, tokenizer.pad_token_id)
    loss_mask = torch.zeros_like(inputs, dtype=torch.bool)
    for row, (ids, mask) in enumerate(rows):
        tokens = torch.tensor(ids, dtype=torch.long)
        inputs[row, :len(mask)] = tokens[:-1]
        targets[row, :len(mask)] = tokens[1:]
        loss_mask[row, :len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return inputs, targets, loss_mask


def _publish(
    path: Path, model: MedhaTransformer, tokenizer: ByteBPETokenizer,
    overwrite: bool, training: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic no-clobber publication handles a competing writer that finishes
    # after the preflight check. Keep the temporary file on the same volume.
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / "weights.pt"
        save_checkpoint(staged, model, tokenizer, training_state=training)
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)


def _load_parent(
    path: Path, device: torch.device,
) -> tuple[MedhaTransformer, ByteBPETokenizer, str]:
    # Hash and deserialize the same open file. A rotation or in-place write
    # must never attach the previous model's identity to a new training run.
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        model, tokenizer = load_checkpoint(stream, device)
        after = os.fstat(stream.fileno())
        if (not os.path.samestat(before, path.stat()) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
            raise ValueError("The parent checkpoint changed during loading. Retry with a stable file.")
    return model, tokenizer, digest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the experimental Nivo research model.")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-seed", type=int,
                        help="Isolate row sampling from dropout for paired experiments.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-embed", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "medha.pt")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "training.txt")
    parser.add_argument("--tokenizer-version", type=int, choices=TOKENIZER_VERSIONS,
                        help=f"Fresh runs default to v{TOKENIZER_VERSION}. Warm starts inherit the checkpoint version.")
    add_balance_argument(parser)
    parser.add_argument("--tokenizer-corpus", type=Path,
                        help="Optional weighted local UTF-8 manifest for BPE only. --corpus supplies chat examples.")
    parser.add_argument("--format", choices=("text", "jsonl"), default="text")
    parser.add_argument("--warm-start", type=Path, help="Load the paired model and vocabulary with a fresh optimizer.")
    parser.add_argument("--numeric-copy-weight", type=float, default=0.0,
                        help="Optional numeric alignment on authored transcription tasks.")
    parser.add_argument("--supervised-only", action="store_true",
                        help="Compute vocabulary logits only at scored next-token positions.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output checkpoint.")
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.batch_size <= 0:
        parser.error("--steps and --batch-size must be positive.")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        parser.error("--learning-rate must be finite and positive.")
    if not math.isfinite(args.numeric_copy_weight) or args.numeric_copy_weight < 0:
        parser.error("--numeric-copy-weight must be finite and nonnegative.")
    if args.tokenizer_version is None and not args.warm_start:
        args.tokenizer_version = TOKENIZER_VERSION
    if args.numeric_copy_weight and args.tokenizer_version == 1:
        parser.error("Numeric alignment requires tokenizer version 2 or 3.")
    if args.tokenizer_balance != "uniform" and not args.tokenizer_corpus:
        parser.error("--tokenizer-balance needs a labeled --tokenizer-corpus manifest.")
    if args.warm_start and args.tokenizer_corpus:
        parser.error("A warm start must reuse the checkpoint vocabulary. Omit --tokenizer-corpus.")
    if args.warm_start and args.warm_start.resolve() == args.checkpoint.resolve():
        parser.error("Use a separate output path to preserve the source checkpoint.")
    if args.checkpoint.resolve() == args.corpus.resolve():
        parser.error("The training corpus and checkpoint must have different paths.")
    if args.checkpoint.is_symlink() or (args.checkpoint.exists() and (not args.checkpoint.is_file() or not args.overwrite)):
        parser.error("Choose a new checkpoint path or pass --overwrite for an existing regular file.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parse = parse_jsonl if args.format == "jsonl" else parse_conversations
    raw = args.corpus.read_bytes()
    conversations = parse(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    del raw
    source_digest = None
    vocabulary_digest = None
    if args.warm_start:
        model, tokenizer, source_digest = _load_parent(args.warm_start, device)
        if args.tokenizer_version is not None and tokenizer.version != args.tokenizer_version:
            parser.error("The tokenizer version must match the source checkpoint.")
        if args.numeric_copy_weight and tokenizer.version == 1:
            parser.error("Numeric alignment requires tokenizer version 2 or 3.")
        config = model.config
    else:
        if args.tokenizer_corpus:
            corpus = load_corpus(args.tokenizer_corpus, balance=args.tokenizer_balance)
            sources = {doc.source for doc in corpus.training + corpus.heldout}
            if args.checkpoint.resolve() in sources | {args.tokenizer_corpus.resolve()}:
                parser.error("The checkpoint must not replace a tokenizer corpus file.")
            tokenizer = corpus.fit(args.vocab_size, version=args.tokenizer_version)
            vocabulary_digest = corpus.training_sha256
            del corpus
        else:
            tokenizer = ByteBPETokenizer.train(
                (message["content"] for conversation in conversations for message in conversation),
                vocab_size=args.vocab_size, version=args.tokenizer_version,
            )
        config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_embed=args.n_embed,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            n_layers=args.n_layers,
        )
        model = MedhaTransformer(config).to(device)
    decimals = decimal_ids(tokenizer, device) if args.numeric_copy_weight else None
    inputs, targets, masks = chat_batch(tokenizer, conversations, config.block_size)
    # Cross-entropy ignores -100. Mask once before sampling, never on the GPU hot path.
    targets.masked_fill_(~masks, -100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.learning_rate * 0.1,
    )
    lengths = (inputs != tokenizer.pad_token_id).sum(dim=1)
    counts = masks.sum(dim=1)
    # Changing prompt length changes dropout's RNG consumption. A separate
    # generator keeps paired runs on identical batches without changing old runs.
    row_rng = None
    if args.batch_seed is not None:
        if not 0 <= args.batch_seed < 2**63:
            parser.error("--batch-seed must be a nonnegative signed 64-bit integer.")
        row_rng = torch.Generator(device="cpu").manual_seed(args.batch_seed)
    batch_order = hashlib.sha256()
    supervised = 0
    print(f"Training {sum(parameter.numel() for parameter in model.parameters()):,} parameters on {device}.")

    model.train()
    for step in range(1, args.steps + 1):
        rows = torch.randint(len(inputs), (args.batch_size,), generator=row_rng)
        if row_rng is not None:
            batch_order.update((json.dumps(rows.tolist(), separators=(",", ":")) + "\n").encode("ascii"))
        # Trim only right-padding. Every row ends in one supervised EOS.
        width = int(lengths[rows].max())
        supervised += int(counts[rows].sum())
        x, y = inputs[rows, :width].to(device), targets[rows, :width].to(device)
        if decimals is None:
            _, loss = model(x, y, supervised_only=args.supervised_only)
        else:
            loss = aligned_loss(model, x, y, tokenizer, decimals, args.numeric_copy_weight,
                                supervised_only=args.supervised_only)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step:5d}/{args.steps} | loss {loss.item():.4f}")
    training = {
        "corpus_sha256": digest, "examples": len(inputs), "tokenizer_version": tokenizer.version,
        "seed": 42, "steps": args.steps, "batch_size": args.batch_size,
        "initial_learning_rate": args.learning_rate, "schedule": "cosine to 10%",
        "tokenizer_corpus_sha256": vocabulary_digest,
        "tokenizer_profile": args.tokenizer_balance if args.tokenizer_corpus else None,
        "warm_start_sha256": source_digest, "numeric_copy_weight": args.numeric_copy_weight,
        "supervised_only": args.supervised_only,
        "supervised_targets_seen": supervised, "device": str(device), "torch": str(torch.__version__),
    }
    if row_rng is not None:
        training.update(batch_seed=args.batch_seed, batch_order_sha256=batch_order.hexdigest())
    _publish(args.checkpoint, model, tokenizer, args.overwrite, training)
    print(f"Saved experimental Nivo weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
