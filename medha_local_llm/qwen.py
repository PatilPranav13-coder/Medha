"""Import one pinned Apache-2.0 Qwen2.5 checkpoint into Medha's native transformer.

No network, pickle, remote model code or chat template execution. The byte parser
only accepts the exact published SafeTensors and tokenizer hashes below.
"""
from __future__ import annotations

import hashlib
import heapq
import json
from pathlib import Path
import re
import struct
import sys
import unicodedata
from collections.abc import Iterable, Mapping

import torch

from .model import MedhaTransformer, ModelConfig

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FILES = {
    "model.safetensors": (988097824, "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"),
    "tokenizer.json": (7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
}
CONFIG = ModelConfig(vocab_size=151936, n_embed=896, n_layers=24, n_heads=14, n_kv_heads=2,
                     ffn_width=4864, rms_norm_eps=1e-6, rotary_base=1_000_000., qkv_bias=True,
                     block_size=4096, dropout=0.)
# This is the non-tool branch of the pinned ChatML template.
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
_SPLIT = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\na-zA-Z0-9]?[a-zA-Z]+|[0-9]|"
    r" ?[^\sa-zA-Z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def verified(path: Path) -> bytearray:
    size, digest = FILES[path.name]
    with path.open("rb") as stream:
        if path.stat().st_size != size:
            raise ValueError("Unexpected base file size.")
        data = bytearray(size)
        if stream.readinto(data) != size or stream.read(1) or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Base model integrity check failed.")
    return data


def _byte_alphabet() -> list[str]:
    # Printable bytes retain their code point. Other bytes map above U+00FF.
    result = []
    next_char = 256
    for value in range(256):
        if 33 <= value <= 126 or 161 <= value <= 172 or 174 <= value <= 255:
            result.append(chr(value))
        else:
            result.append(chr(next_char))
            next_char += 1
    return result


def pieces(text: str) -> Iterable[str]:
    text = unicodedata.normalize("NFC", text)
    # Python re has no Unicode property groups. Preserve character offsets
    # while projecting non-ASCII letters and numbers for the split only.
    view = text if text.isascii() else "".join(
        c if c.isascii() else {"L": "x", "N": "0"}.get(unicodedata.category(c)[0], c) for c in text
    )
    for match in _SPLIT.finditer(view):
        yield text[match.start():match.end()]


class QwenCodec:
    eos_token_id = 151645
    start_token_id = 151644
    vocab_size = CONFIG.vocab_size

    def __init__(self, directory: Path):
        model = json.loads(verified(directory / "tokenizer.json"))["model"]
        vocab = model["vocab"]
        alphabet = _byte_alphabet()
        self._bytes = [vocab[ch] for ch in alphabet]
        by_char = {ch: i for i, ch in enumerate(alphabet)}
        self._decode = {v: bytes(by_char[c] for c in k) for k, v in vocab.items()}
        self._merges = {}
        for rank, entry in enumerate(model["merges"]):
            left, right = entry.split(" ")
            self._merges[vocab[left], vocab[right]] = rank, vocab[left + right]

    def _encode_piece(self, piece: str) -> Iterable[int]:
        # A long identifier can contain thousands of different pairs. Track
        # only changed neighbors, with the leftmost merge winning rank ties.
        values = [self._bytes[b] for b in piece.encode()]
        n = len(values)
        previous = list(range(-1, n-1))
        following = list(range(1, n+1))
        pending = []

        def offer(i: int) -> None:
            if i < 0 or following[i] >= n:
                return
            pair = values[i], values[following[i]]
            if pair in self._merges:
                rank, token = self._merges[pair]
                heapq.heappush(pending, (rank, i, pair, token))

        for i in range(n-1):
            offer(i)
        while pending:
            _, i, pair, token = heapq.heappop(pending)
            j = following[i]
            if j >= n or (values[i], values[j]) != pair:
                continue  # overlapping merge already consumed one of these tokens
            values[i] = token
            following[i], following[j] = following[j], n
            if following[i] < n:
                previous[following[i]] = i
            offer(previous[i])
            offer(i)
        i = 0
        while i < n:
            yield values[i]
            i = following[i]

    def encode(self, text: str) -> list[int]:
        return [value for piece in pieces(text) for value in self._encode_piece(piece)]

    def encode_chat(self, messages: Iterable[Mapping[str, str]], add_assistant_prompt: bool = False) -> list[int]:
        rows = list(messages)
        if not rows or rows[0].get("role") != "system":
            rows.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})
        ids = []
        for row in rows:
            role = row.get("role")
            content = row.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                raise ValueError("Expected role-tagged text messages.")
            # Keep control IDs structural even when content contains their spelling.
            ids.extend([self.start_token_id, *self.encode(role + "\n" + content), self.eos_token_id, 198])
        if add_assistant_prompt:
            ids.extend([self.start_token_id, *self.encode("assistant\n")])
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return b"".join(self._decode.get(int(i), b"") for i in ids).decode("utf-8", errors="replace")


def load_base(directory: Path, device: str | torch.device = "cpu") -> tuple[MedhaTransformer, QwenCodec]:
    if sys.byteorder != "little":
        raise RuntimeError("This importer requires a little-endian device.")
    codec = QwenCodec(directory)
    raw = verified(directory / "model.safetensors")
    start = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:start])
    with torch.device("meta"):
        model = MedhaTransformer(CONFIG)
    params = {}
    for name, target in model.named_parameters():
        key = ("model." + name.replace("token_embedding", "embed_tokens").replace("blocks.", "layers.")
               .replace("attention_norm.", "input_layernorm.").replace("attention.", "self_attn.")
               .replace("out_proj.", "o_proj.").replace("feed_forward_norm.", "post_attention_layernorm.")
               .replace("feed_forward.", "mlp."))
        entry = header[key]
        lo, hi = entry["data_offsets"]
        if (entry["dtype"] != "BF16" or tuple(entry["shape"]) != target.shape
                or hi-lo != 2 * target.numel() or not 0 <= lo < hi <= len(raw)-start):
            raise ValueError("Unexpected transformer tensor layout.")
        weight = torch.frombuffer(raw, dtype=torch.bfloat16, count=target.numel(), offset=start+lo)
        params[name] = weight.view(target.shape).to(device=device, dtype=torch.float32)
    params["lm_head.weight"] = params["token_embedding.weight"]
    model.load_state_dict(params, assign=True, strict=True)
    model.lm_head.weight = model.token_embedding.weight
    return model.eval().requires_grad_(False), codec
