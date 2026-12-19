"""Train Medha's experimental model from trusted, local chat examples."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from medha_local_llm.model import MedhaTransformer, ModelConfig, save_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).parent
Conversation = list[dict[str, str]]


def parse_conversations(text: str) -> list[Conversation]:
    """Read complete, alternating User:/Medha: pairs, one message per line."""
    conversations: list[Conversation] = []
    pending_user: str | None = None
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        prefix = "User: " if pending_user is None else "Medha: "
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
        raise ValueError("The corpus must contain complete User:/Medha: training pairs.")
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
    specials = tokenizer.special_token_ids
    predicted_roles = {specials[name] for name in ("<assistant>", "<tool_call>") if name in specials}
    controls = set(specials.values())
    rows = []
    for index, messages in enumerate(conversations, 1):
        _validate_chat(messages)
        ids = tokenizer.encode_chat(messages)
        if len(ids) - 1 > block_size:
            raise ValueError(f"Chat example {index} needs --block-size >= {len(ids) - 1}.")
        # The role token is a conditioning input, not a target. Only the final
        # assistant EOS is learned. Padding and tool results never contribute.
        supervise = False
        mask = []
        for token in ids[1:]:
            if token == tokenizer.eos_token_id:
                mask.append(True)
            elif token in controls:
                supervise = token in predicted_roles
                mask.append(False)
            else:
                mask.append(supervise)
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


def _publish(path: Path, model: MedhaTransformer, tokenizer: ByteBPETokenizer, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic no-clobber publication handles a competing writer that finishes
    # after the preflight check. Keep the temporary file on the same volume.
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / "weights.pt"
        save_checkpoint(staged, model, tokenizer)
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the experimental Medha research model.")
    parser.add_argument("--steps", type=int, default=2500)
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
    parser.add_argument("--tokenizer-version", type=int, choices=(1, 2), default=2)
    parser.add_argument("--format", choices=("text", "jsonl"), default="text")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output checkpoint.")
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.batch_size <= 0:
        parser.error("--steps and --batch-size must be positive.")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        parser.error("--learning-rate must be finite and positive.")
    if args.checkpoint.resolve() == args.corpus.resolve():
        parser.error("The training corpus and checkpoint must have different paths.")
    if args.checkpoint.is_symlink() or (args.checkpoint.exists() and not args.overwrite):
        parser.error("Choose a new checkpoint path or pass --overwrite for an existing regular file.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parse = parse_jsonl if args.format == "jsonl" else parse_conversations
    conversations = parse(args.corpus.read_text(encoding="utf-8"))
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
    inputs, targets, masks = chat_batch(tokenizer, conversations, config.block_size)
    model = MedhaTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"Training {sum(parameter.numel() for parameter in model.parameters()):,} parameters on {device}.")

    model.train()
    for step in range(1, args.steps + 1):
        rows = torch.randint(len(inputs), (args.batch_size,))
        _, loss = model(inputs[rows].to(device), targets[rows].to(device), loss_mask=masks[rows].to(device))
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"step {step:5d}/{args.steps} | loss {loss.item():.4f}")
    _publish(args.checkpoint, model, tokenizer, args.overwrite)
    print(f"Saved experimental Medha weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
