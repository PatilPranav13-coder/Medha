"""Native byte BPE with versioned lexical boundaries and protected control IDs."""
from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping

TOKENIZER_VERSION = 2
MAX_VOCAB_SIZE = 131_072
BYTE_VOCAB_SIZE = 256

# Version 1 remains the Python API default so existing chat and specialist
# checkpoints see exactly the byte IDs, merge ranks and role IDs they learned.
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>")
SPECIAL_TOKENS_V2 = SPECIAL_TOKENS + (
    "<pre>", "<mid>", "<suf>", "<tool_call>", "<tool_result>",
    "<think>", "</think>", "<cite>", "</cite>",
)
_PRETOKEN = re.compile(r"\s+| ?\w+| ?[^\w\s]+", re.UNICODE)

# Preserve each newline and keep indentation separate from the next identifier.
# Decimal digits form groups of at most three, independent of the surrounding
# name, exponent, decimal point or sign. Keep combining marks in Hindi words.
_PRETOKEN_V2 = re.compile(
    r"\r\n|[\r\n]| {1,256}|\t{1,256}|[^\S \t\r\n]{1,256}"
    r"|\d{1,3}|[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]{1,3}|[\u2080-\u2089]{1,3}|_{1,256}"
    r"|(?:(?![\u2070\u00b9\u00b2\u00b3\u2074-\u2079\u2080-\u2089])"
    r"[^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962\u0963\u200c\u200d]){1,256}"
    r"|\*\*=|//=|<<=|>>=|\*\*|//|<<|>>|::|:=|->|=>|==|!=|<=|>=|&&|\|\||[+\-*/%&|^]="
    r"|."
)
# A v2 lexical piece has at most 256 Unicode scalars, each up to four UTF-8
# bytes. A malformed merge table can double the byte length at each step.
_MAX_V2_TOKEN_BYTES = 256 * 4
_MAX_LEGACY_EXPANDED_BYTES = 64 * 1024 * 1024


def special_tokens(version: int = 1) -> tuple[str, ...]:
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported tokenizer version.")
    return SPECIAL_TOKENS if version == 1 else SPECIAL_TOKENS_V2


def pretokenize(text: str, *, version: int = 1) -> Iterator[str]:
    """Use the same lossless partition for merge training and encoding."""
    special_tokens(version)
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    pattern = _PRETOKEN if version == 1 else _PRETOKEN_V2
    return (match.group() for match in pattern.finditer(text))


class ByteBPETokenizer:
    """Train and apply Medha's byte-pair encoding vocabulary."""

    def __init__(self, merges: Iterable[tuple[int, int]] = (), *, version: int = 1) -> None:
        specials = special_tokens(version)
        self.version = version
        self.merges: list[tuple[int, int]] = []
        self._merge_ranks: dict[tuple[int, int], int] = {}
        self._token_bytes = [bytes((value,)) for value in range(BYTE_VOCAB_SIZE)]
        expanded_bytes = BYTE_VOCAB_SIZE
        for pair in merges:
            next_id = len(self._token_bytes)
            if next_id + len(specials) >= MAX_VOCAB_SIZE:
                raise ValueError("Tokenizer vocabulary exceeds the supported size.")
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(value) is not int or not 0 <= value < next_id for value in pair)):
                raise ValueError("BPE merge must reference two earlier token IDs.")
            left, right = pair
            if (left, right) in self._merge_ranks:
                raise ValueError("Duplicate BPE merge.")
            size = len(self._token_bytes[left]) + len(self._token_bytes[right])
            expanded_bytes += size
            if ((version == 2 and size > _MAX_V2_TOKEN_BYTES)
                    or (version == 1 and expanded_bytes > _MAX_LEGACY_EXPANDED_BYTES)):
                raise ValueError("BPE merge expansion exceeds the supported byte limit.")
            self._merge_ranks[left, right] = len(self.merges)
            self.merges.append((left, right))
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._special_ids = {
            token: len(self._token_bytes) + index for index, token in enumerate(specials)
        }
        self._special_by_id = {index: token for token, index in self._special_ids.items()}
        pattern = "|".join(re.escape(token) for token in sorted(specials, key=len, reverse=True))
        self._special_pattern = re.compile(f"({pattern})")

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        vocab_size: int = 512,
        min_frequency: int = 2,
        *,
        version: int = 1,
    ) -> "ByteBPETokenizer":
        """Count lexical pieces once. Later merges update only the affected pieces."""
        minimum = BYTE_VOCAB_SIZE + len(special_tokens(version))
        if version == 1 and vocab_size <= minimum:
            return cls()
        if (type(vocab_size) is not int or not minimum <= vocab_size <= MAX_VOCAB_SIZE
                or type(min_frequency) is not int or min_frequency < 1):
            raise ValueError("Invalid tokenizer size or merge frequency.")
        corpus = (texts,) if isinstance(texts, str) else texts
        pieces: Counter[str] = Counter()
        for text in corpus:
            if isinstance(text, str):
                pieces.update(pretokenize(text, version=version))
        return learn_bpe(pieces, vocab_size, min_frequency, version=version)

    @property
    def vocab_size(self) -> int:
        return len(self._token_bytes) + len(self._special_ids)

    @property
    def pad_token_id(self) -> int:
        return self._special_ids["<pad>"]

    @property
    def bos_token_id(self) -> int:
        return self._special_ids["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return self._special_ids["<eos>"]

    @property
    def special_token_ids(self) -> Mapping[str, int]:
        return dict(self._special_ids)

    def _encode_piece(self, piece: str) -> list[int]:
        symbols = list(piece.encode("utf-8"))
        while len(symbols) > 1:
            candidates = (
                (self._merge_ranks[pair], index, pair)
                for index, pair in enumerate(zip(symbols, symbols[1:]))
                if pair in self._merge_ranks
            )
            best = min(candidates, default=None)
            if best is None:
                break
            _, _, pair = best
            merged_id = BYTE_VOCAB_SIZE + self._merge_ranks[pair]
            output: list[int] = []
            index = 0
            while index < len(symbols):
                if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
                    output.append(merged_id)
                    index += 2
                else:
                    output.append(symbols[index])
                    index += 1
            symbols = output
        return symbols

    def encode(self, text: str, allow_special_tokens: bool = False) -> list[int]:
        """Allow control spellings only when explicitly encoding a trusted template."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        result: list[int] = []
        # Cache repeated words within one call. Do not retain one user's text
        # across requests in a shared tokenizer.
        cache: dict[str, list[int]] = {}
        for index, part in enumerate(self._special_pattern.split(text) if allow_special_tokens else [text]):
            if index % 2:
                result.append(self._special_ids[part])
                continue
            for word in pretokenize(part, version=self.version):
                tokens = cache.get(word)
                if tokens is None:
                    tokens = self._encode_piece(word)
                    if len(cache) < 4096 and len(word) <= 128:
                        cache[word] = tokens
                result.extend(tokens)
        return result

    def encode_fim(self, prefix: str, suffix: str, middle: str | None = None) -> list[int]:
        """Supply a completion prompt or a complete prefix/suffix/middle example."""
        if self.version != 2:
            raise ValueError("Fill-in-the-middle requires tokenizer version 2.")
        ids = self._special_ids
        result = [self.bos_token_id, ids["<pre>"], *self.encode(prefix),
                  ids["<suf>"], *self.encode(suffix), ids["<mid>"]]
        if middle is not None:
            result.extend(self.encode(middle))
            result.append(self.eos_token_id)
        return result

    def encode_chat(
        self,
        messages: Iterable[Mapping[str, str]],
        add_assistant_prompt: bool = False,
    ) -> list[int]:
        """Encode role-tagged turns without allowing message text to forge roles."""
        role_tokens = {
            "system": self._special_ids["<system>"],
            "user": self._special_ids["<user>"],
            "assistant": self._special_ids["<assistant>"],
        }
        if self.version == 2:
            role_tokens["tool_call"] = self._special_ids["<tool_call>"]
            role_tokens["tool"] = role_tokens["tool_result"] = self._special_ids["<tool_result>"]
        result = [self.bos_token_id]
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or role not in role_tokens or not isinstance(content, str):
                raise ValueError("Each chat message needs a supported role and string content.")
            result.append(role_tokens[role])
            result.extend(self.encode(content))
        if add_assistant_prompt:
            result.append(role_tokens["assistant"])
        else:
            result.append(self.eos_token_id)
        return result

    def token_bytes(self, token: int, *, skip_special_tokens: bool = False) -> bytes:
        """A byte token can end in the middle of a UTF-8 character."""
        if token in self._special_by_id:
            return b"" if skip_special_tokens else self._special_by_id[token].encode("utf-8")
        if 0 <= token < len(self._token_bytes):
            return self._token_bytes[token]
        raise ValueError(f"Token id {token} is outside this vocabulary.")

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        raw = b"".join(self.token_bytes(int(t), skip_special_tokens=skip_special_tokens) for t in token_ids)
        return raw.decode("utf-8", errors="replace")

    def state(self) -> dict[str, object]:
        return {
            "version": self.version,
            "merges": [[left, right] for left, right in self.merges],
        }

    @classmethod
    def from_state(cls, state: object) -> "ByteBPETokenizer":
        if not isinstance(state, dict) or type(state.get("version")) is not int:
            raise ValueError("Expected a versioned tokenizer state.")
        raw_merges = state.get("merges")
        if not isinstance(raw_merges, list) or not all(isinstance(pair, list) for pair in raw_merges):
            raise ValueError("Tokenizer checkpoint is missing its list of BPE merges.")
        return cls(raw_merges, version=state["version"])


def learn_bpe(
    pieces: Counter[str], size: int, min_frequency: int = 2, *, version: int = 1,
) -> ByteBPETokenizer:
    """Use weighted unique pieces and update only words touched by each merge."""
    minimum = BYTE_VOCAB_SIZE + len(special_tokens(version))
    if (type(size) is not int or not minimum <= size <= MAX_VOCAB_SIZE
            or type(min_frequency) is not int or min_frequency < 1):
        raise ValueError("Invalid tokenizer size or merge frequency.")
    words = [list(piece.encode("utf-8")) for piece in pieces]
    frequencies = list(pieces.values())
    weights: Counter[tuple[int, int]] = Counter()
    users: dict[tuple[int, int], set[int]] = defaultdict(set)
    token_bytes = [bytes((value,)) for value in range(BYTE_VOCAB_SIZE)]
    for index, word in enumerate(words):
        for pair, count in Counter(zip(word, word[1:])).items():
            weights[pair] += frequencies[index] * count
            users[pair].add(index)

    def key(pair: tuple[int, int]) -> tuple[int, bytes, tuple[int, int]]:
        return -weights[pair], token_bytes[pair[0]] + token_bytes[pair[1]], pair

    heap = [key(pair) for pair in weights]
    heapq.heapify(heap)
    merges = []
    for _ in range(size - minimum):
        while heap:
            frequency, _, pair = heapq.heappop(heap)
            if frequency == -weights[pair]:
                break
        else:
            break
        if -frequency < min_frequency:
            break
        token_id = len(token_bytes)
        token_bytes.append(token_bytes[pair[0]] + token_bytes[pair[1]])
        merges.append(pair)
        touched = set()
        for index in tuple(users[pair]):
            word = words[index]
            old = Counter(zip(word, word[1:]))
            output: list[int] = []
            offset = 0
            while offset < len(word):
                if offset + 1 < len(word) and (word[offset], word[offset + 1]) == pair:
                    output.append(token_id)
                    offset += 2
                else:
                    output.append(word[offset])
                    offset += 1
            words[index] = output
            new = Counter(zip(output, output[1:]))
            for changed in old.keys() | new.keys():
                difference = new[changed] - old[changed]
                if not difference:
                    continue
                weights[changed] += frequencies[index] * difference
                if new[changed]:
                    users[changed].add(index)
                else:
                    users[changed].discard(index)
                    if not users[changed]:
                        del users[changed]
                if not weights[changed]:
                    del weights[changed]
                touched.add(changed)
        for changed in touched:
            if weights[changed]:
                heapq.heappush(heap, key(changed))
        if len(heap) > 4 * len(weights) + 1000:
            heap = [key(pair) for pair in weights]
            heapq.heapify(heap)
    return ByteBPETokenizer(merges, version=version)
