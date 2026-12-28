"""Native byte BPE with versioned lexical boundaries and protected control IDs."""
from __future__ import annotations

import codecs
import heapq
import operator
import re
import sys
import unicodedata
from array import array
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import lru_cache
from itertools import chain

TOKENIZER_VERSION = 3
TOKENIZER_VERSIONS = (1, 2, 3)
MAX_VOCAB_SIZE = 131_072
BYTE_VOCAB_SIZE = 256

# V1 has a distinct six-ID control block. Never renumber it on load.
SPECIAL_TOKENS_V1 = ("<pad>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>")
SPECIAL_TOKENS_V2 = SPECIAL_TOKENS_V1 + (
    "<pre>", "<mid>", "<suf>", "<tool_call>", "<tool_result>",
    "<think>", "</think>", "<cite>", "</cite>",
)
SPECIAL_TOKENS = SPECIAL_TOKENS_V2
SUPERVISED_ROLES = frozenset({"assistant", "tool_call"})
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
# A v2/v3 lexical piece has at most 256 Unicode scalars, each up to four UTF-8
# bytes. A malformed merge table can double the byte length at each step.
_MAX_V2_TOKEN_BYTES = 256 * 4
_MAX_LEGACY_EXPANDED_BYTES = 64 * 1024 * 1024


def special_tokens(version: int = TOKENIZER_VERSION) -> tuple[str, ...]:
    if type(version) is not int or version not in TOKENIZER_VERSIONS:
        raise ValueError("Unsupported tokenizer version.")
    return SPECIAL_TOKENS_V1 if version == 1 else SPECIAL_TOKENS_V2


# The original v2 format shipped without a splitter field. Keep that exact
# pattern above for existing models, including the first Nivaru pilot.
_UNICODE_SPLITTER = "unicode"
# Readers predating this encoding must reject the new tag instead of silently
# replaying a shortest-path checkpoint with the rank-ordered encoder.
_SHORTEST_SPLITTER = "unicode-shortest"
_PIECE_LIMIT = 256


@lru_cache(maxsize=2)
def _unicode_pattern(v3: bool) -> re.Pattern[str]:
    # Python re has no \p{M}. Build the class once, including spacing and
    # enclosing marks (Mc and Me), even when their combining class is zero.
    marks = "".join(chr(i) for i in range(sys.maxunicode + 1)
                    if unicodedata.category(chr(i)).startswith("M"))
    # Bypass the large Unicode class for ASCII. ASCII contains no marks.
    extender = r"(?=[^\x00-\x7f])[" + re.escape(marks) + "\u200c\u200d]"
    superscripts = "⁰¹²³⁴⁵⁶⁷⁸⁹"
    subscripts = "₀₁₂₃₄₅₆₇₈₉"
    letter = rf"(?![{superscripts}{subscripts}])[^\W\d_]"
    rest = rf"(?:{letter}|{extender})"
    # At the length cap, back up to the preceding base instead of cutting
    # between a letter and its marks or immediately after a joining control.
    boundary = rf"(?!{extender})(?!(?<=[\u200c\u200d]){letter})"
    emoji = r"[\U0001f000-\U0001faff\u2600-\u27bf][\ufe0e\ufe0f\U0001f3fb-\U0001f3ff]{0,2}"
    # Preserve the exact operator list of the tagged v2 checkpoints. V3
    # can learn runs like "):", " =>" and "://" without crossing digits,
    # underscores, line breaks, or an adjacent identifier.
    punctuation = r"|\*\*=|//=|<<=|>>=|\*\*|//|<<|>>|::|:=|->|=>|==|!=|<=|>=|&&|\|\||[+\-*/%&|^]="
    follower = letter
    if v3:
        symbol = r"[\x21-\x2f\x3a-\x40\x5b-\x5e\x60\x7b-\x7e]"
        punctuation = rf"| {symbol}{{1,255}}|{symbol}{{1,256}}"
        follower = rf"(?:{letter}|{symbol})"
    return re.compile(
        rf" {letter}{rest}{{0,254}}{boundary}|{letter}{rest}{{0,255}}{boundary}"
        # The final ordinary space belongs to the following word. Tabs,
        # newlines and any additional indentation retain separate boundaries.
        rf"|\r\n|[\r\n]| {{1,256}}(?!{follower})|\t{{1,256}}|[^\S \t\r\n]{{1,256}}"
        rf"|\d{{1,3}}|[{superscripts}]{{1,3}}|[{subscripts}]{{1,3}}|_{{1,256}}"
        rf"{punctuation}"
        r"|[\U0001f1e6-\U0001f1ff]{2}"
        rf"|{emoji}(?:\u200d{emoji}){{0,62}}|."
    )


def _pattern(version: int, unicode_v2: bool) -> re.Pattern[str]:
    if type(unicode_v2) is not bool or (unicode_v2 and version != 2):
        raise ValueError("The unicode_v2 option requires tokenizer version 2.")
    if version == 1:
        return _PRETOKEN
    if version == 2 and not unicode_v2:
        return _PRETOKEN_V2
    return _unicode_pattern(version == 3)


def _check_encoding(version: int, shortest: bool) -> None:
    if type(shortest) is not bool or (shortest and version == 1):
        raise ValueError("Shortest encoding requires tokenizer version 2 or 3 and a Boolean option.")


def validate_training_options(size: int, version: int, min_frequency: int, *, shortest: bool = False) -> int:
    """Return the number of reserved IDs, rejecting invalid requests before scanning text."""
    minimum = BYTE_VOCAB_SIZE + len(special_tokens(version))
    _check_encoding(version, shortest)
    if type(size) is not int or not minimum <= size <= MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be an integer from {minimum} to {MAX_VOCAB_SIZE} "
                         f"for tokenizer v{version} (256 bytes + {minimum - 256} special tokens minimum).")
    if type(min_frequency) is not int or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer.")
    return minimum


def pretokenize(text: str, *, version: int = TOKENIZER_VERSION, unicode_v2: bool = False) -> Iterator[str]:
    """Use the same lossless partition for merge training and encoding."""
    special_tokens(version)
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    pattern = _pattern(version, unicode_v2)
    return (match.group() for match in pattern.finditer(text))


class _PieceCache:
    """A bounded memo for one encode call or one trusted training batch."""

    def __init__(self) -> None:
        self.items: dict[str, list[int]] = {}
        self.remaining = 65536


class _ShortestPieces:
    """Minimum number of learned tokens for each bounded Unicode piece."""

    def __init__(self, token_bytes: list[bytes]) -> None:
        self.token_bytes = token_bytes
        self.ids: dict[bytes, int] = {}
        widths: dict[bytes, set[int]] = defaultdict(set)
        for token, word in enumerate(token_bytes):
            # Byte-equivalent derivations use the earlier token ID.
            self.ids.setdefault(word, token)
            if len(word) >= 4:
                widths[word[:4]].add(len(word))
        # Two- and three-byte entries can end inside the four-byte prefix.
        # Store only widths, never vocabulary-sized candidate lists per step.
        self.widths = {key: (2, 3, *sorted(values)) for key, values in widths.items()}

    def encode(self, piece: str) -> list[int]:
        raw = piece.encode("utf-8")
        if raw in self.ids:
            return [self.ids[raw]]
        n = len(raw)
        costs = [0] * (n + 1)
        first = list(raw)  # Every byte is a valid fallback.
        for start in range(n - 1, -1, -1):
            best = 1 + costs[start + 1]
            for width in self.widths.get(raw[start:start + 4], (2, 3)):
                end = start + width
                if end > n:
                    break
                # Ascending widths and <= prefer the longest first token on ties.
                if 1 + costs[end] <= best:
                    token = self.ids.get(raw[start:end])
                    if token is not None:
                        best = 1 + costs[end]
                        first[start] = token
            costs[start] = best
        result = []
        pos = 0
        while pos < n:
            token = first[pos]
            result.append(token)
            pos += len(self.token_bytes[token])
        return result


class ByteBPETokenizer:
    """Train and apply Nivaru's byte-pair encoding vocabulary."""

    def __init__(
        self, merges: Iterable[tuple[int, int]] = (), *, version: int = TOKENIZER_VERSION,
        shortest: bool = False, unicode_v2: bool = False, digit_bytes: bool = False,
    ) -> None:
        if type(digit_bytes) is not bool or (digit_bytes and version != 3):
            raise ValueError("Decimal byte encoding requires tokenizer v3.")
        self.digit_bytes = digit_bytes
        specials = special_tokens(version)
        _check_encoding(version, shortest)
        self.version = version
        self._pattern = _pattern(version, unicode_v2 or (version == 2 and shortest))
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
            if ((version >= 2 and size > _MAX_V2_TOKEN_BYTES)
                    or (version == 1 and expanded_bytes > _MAX_LEGACY_EXPANDED_BYTES)):
                raise ValueError("BPE merge expansion exceeds the supported byte limit.")
            self._merge_ranks[left, right] = len(self.merges)
            self.merges.append((left, right))
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        # The index contains ordinary bytes and merges only. Control IDs
        # are deliberately outside this table.
        self._shortest = _ShortestPieces(self._token_bytes) if version == 3 or shortest else None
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
        version: int = TOKENIZER_VERSION,
        shortest: bool = False, unicode_v2: bool = False,
    ) -> "ByteBPETokenizer":
        """Count lexical pieces once. Later merges update only the affected pieces."""
        minimum = validate_training_options(vocab_size, version, min_frequency, shortest=shortest)
        if vocab_size == minimum:
            return cls(version=version, shortest=shortest, unicode_v2=unicode_v2)
        corpus = (texts,) if isinstance(texts, str) else texts
        pieces: Counter[str] = Counter()
        for text in corpus:
            if isinstance(text, str):
                pieces.update(pretokenize(text, version=version, unicode_v2=unicode_v2 or (version == 2 and shortest)))
        return learn_bpe(pieces, vocab_size, min_frequency, version=version, shortest=shortest, unicode_v2=unicode_v2)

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
        # Optional v3 pilot profile. Reuse existing ASCII byte IDs so unseen
        # decimal values compose out of the same ten symbols as familiar ones.
        if self.digit_bytes and piece.isascii() and piece.isdecimal():
            return list(piece.encode("ascii"))
        if self._shortest is not None:
            return self._shortest.encode(piece)
        symbols = list(piece.encode("utf-8"))
        # For typical short words, splice the best adjacent pair in place.
        # Newly formed pairs always rank later. For longer pieces use the
        # neighbor heap, except for simple runs that collapse in a few scans.
        if len(symbols) >= 16:
            if len(symbols) > 1024 or len(set(symbols)) > 2:
                return self._encode_long(symbols)
            return self._encode_run(symbols)
        ranks = self._merge_ranks
        while len(symbols) > 1:
            best = len(ranks)
            for index, pair in enumerate(zip(symbols, symbols[1:])):
                rank = ranks.get(pair)
                if rank is not None and rank < best:
                    best, position = rank, index
            if best == len(ranks):
                break
            symbols[position] = BYTE_VOCAB_SIZE + best
            del symbols[position + 1]
        return symbols

    def _encode_run(self, symbols: list[int]) -> list[int]:
        """Collapse many equal adjacent pairs in one scan of a repeated run."""
        ranks = self._merge_ranks
        while len(symbols) > 1:
            best = min((ranks[p] for p in zip(symbols, symbols[1:]) if p in ranks), default=None)
            if best is None:
                break
            left, right = self.merges[best]
            output = []
            index = 0
            while index < len(symbols):
                if symbols[index] == left and index + 1 < len(symbols) and symbols[index + 1] == right:
                    output.append(BYTE_VOCAB_SIZE + best)
                    index += 2
                else:
                    output.append(symbols[index])
                    index += 1
            symbols = output
        return symbols

    def _encode_long(self, symbols: list[int]) -> list[int]:
        """Update only the two adjacent pairs after merging a long identifier."""
        ranks = self._merge_ranks
        queue = [(ranks[pair], i) for i, pair in enumerate(zip(symbols, symbols[1:])) if pair in ranks]
        if not queue:
            return symbols
        heapq.heapify(queue)
        size = len(symbols)
        previous = list(range(-1, size - 1))
        following = list(range(1, size + 1))
        # Every merge references earlier IDs. A newly formed pair must rank
        # after this merge. Original positions break overlapping ties leftmost.
        while queue:
            rank, left = heapq.heappop(queue)
            right = following[left]
            if right == size or (symbols[left], symbols[right]) != self.merges[rank]:
                continue  # Stale entry after a neighboring merge.
            symbols[left] = BYTE_VOCAB_SIZE + rank
            following[left] = after = following[right]
            following[right] = size
            symbols[right] = -1
            if after != size:
                previous[after] = left
                candidate = ranks.get((symbols[left], symbols[after]))
                if candidate is not None:
                    heapq.heappush(queue, (candidate, left))
            before = previous[left]
            if before >= 0:
                candidate = ranks.get((symbols[before], symbols[left]))
                if candidate is not None:
                    heapq.heappush(queue, (candidate, before))
        return [token for token in symbols if token >= 0]

    def _cached_piece(self, word: str, cache: _PieceCache) -> list[int]:
        tokens = cache.items.get(word)
        if tokens is None:
            tokens = self._encode_piece(word)
            if len(cache.items) < 4096 and len(word) <= 256 and len(tokens) <= cache.remaining:
                cache.items[word] = tokens
                cache.remaining -= len(tokens)
        return tokens

    def _parts(
        self, text: str, allow_special_tokens: bool, cache: _PieceCache | None = None,
    ) -> Iterator[Sequence[int]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        # The cache is scoped to a single call, never shared between users.
        if cache is None:
            cache = _PieceCache()
        pattern = self._pattern
        markers = self._special_pattern.finditer(text) if allow_special_tokens else ()
        start = 0
        for marker in chain(markers, (None,)):
            end = marker.start() if marker else len(text)
            if not self.merges:
                for offset in range(start, end, 8192):
                    yield text[offset:min(end, offset + 8192)].encode("utf-8")
            else:
                for match in pattern.finditer(text, start, end):
                    yield self._cached_piece(match[0], cache)
            if marker:
                yield (self._special_ids[marker.group()],)
                start = marker.end()

    def encode(self, text: str, allow_special_tokens: bool = False) -> list[int]:
        """Recognize control spellings only in explicitly trusted templates."""
        result: list[int] = []
        for part in self._parts(text, allow_special_tokens):
            result.extend(part)
        return result

    def iter_encode(self, text: str, allow_special_tokens: bool = False) -> Iterator[int]:
        """Emit the same IDs as encode without building a document-sized list."""
        return chain.from_iterable(self._parts(text, allow_special_tokens))

    def iter_encode_chunks(self, chunks: Iterable[str]) -> Iterator[int]:
        """Encode a v2/v3 text stream exactly as one string, without accepting controls.

        A v2/v3 piece is at most 256 characters. One more character decides
        whether a trailing space or mark belongs to the next piece. Carry
        an undecided suffix starting at a piece boundary. Legacy v1 has
        unbounded word length.
        """
        if self.version == 1:
            raise ValueError("Chunked input requires tokenizer version 2 or 3.")
        cache = _PieceCache()
        pending = ""
        for chunk in chunks:
            if not isinstance(chunk, str):
                raise TypeError("Expected decoded text chunks.")
            for offset in range(0, len(chunk), 8192):
                block = pending + chunk[offset:offset + 8192]
                if not self.merges:
                    yield from block.encode("utf-8")
                    continue
                if len(block) <= _PIECE_LIMIT:
                    pending = block
                    continue
                end = 0
                for match in self._pattern.finditer(block):
                    if match.start() + _PIECE_LIMIT >= len(block):
                        break
                    yield from self._cached_piece(match[0], cache)
                    end = match.end()
                pending = block[end:]
        for part in self._parts(pending, False, cache):
            yield from part

    def count_tokens(self, text: str, allow_special_tokens: bool = False) -> int:
        """Measure an exact prompt cost using only per-piece token buffers."""
        return sum(map(len, self._parts(text, allow_special_tokens)))

    def encode_tail(self, text: str, limit: int) -> list[int]:
        """Keep the longest suffix of intact token IDs starting at a UTF-8 boundary."""
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative token limit.")
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not limit:
            return []
        tokens = deque(self.iter_encode(text), maxlen=limit)
        # An ID can start with a continuation byte even after a BPE merge.
        while tokens and self._token_bytes[tokens[0]][0] & 0xC0 == 0x80:
            tokens.popleft()
        return list(tokens)

    def encode_fim(self, prefix: str, suffix: str, middle: str | None = None) -> list[int]:
        """Supply a completion prompt or a complete prefix/suffix/middle example."""
        if self.version == 1:
            raise ValueError("Fill-in-the-middle requires tokenizer version 2 or 3.")
        ids = self._special_ids
        result = [self.bos_token_id, ids["<pre>"], *self.encode(prefix),
                  ids["<suf>"], *self.encode(suffix), ids["<mid>"]]
        if middle is not None:
            result.extend(self.encode(middle))
            result.append(self.eos_token_id)
        return result

    def _chat_parts(
        self, messages: Iterable[Mapping[str, str]], cache: _PieceCache,
    ) -> Iterator[tuple[int, str, Iterator[Sequence[int]]]]:
        """Keep trusted role boundaries distinct from ordinary message bytes."""
        role_tokens = {
            "system": self._special_ids["<system>"],
            "user": self._special_ids["<user>"],
            "assistant": self._special_ids["<assistant>"],
        }
        if self.version >= 2:
            role_tokens["tool_call"] = self._special_ids["<tool_call>"]
            role_tokens["tool"] = role_tokens["tool_result"] = self._special_ids["<tool_result>"]
        for message in messages:
            role, content = message.get("role"), message.get("content")
            if not isinstance(role, str) or role not in role_tokens or not isinstance(content, str):
                raise ValueError("Each chat message needs a supported role and string content.")
            yield role_tokens[role], role, self._parts(content, False, cache)

    def encode_chat(
        self,
        messages: Iterable[Mapping[str, str]],
        add_assistant_prompt: bool = False,
    ) -> list[int]:
        """Encode role-tagged turns without allowing message text to forge roles."""
        result = [self.bos_token_id]
        for marker, _, parts in self._chat_parts(messages, _PieceCache()):
            result.append(marker)
            for part in parts:
                result.extend(part)
        result.append(self._special_ids["<assistant>"] if add_assistant_prompt else self.eos_token_id)
        return result

    def encode_training_chats(
        self, conversations: Iterable[Sequence[Mapping[str, str]]],
    ) -> Iterator[tuple[list[int], list[bool]]]:
        """Yield chat IDs and a mask for ids[1:] from validated training rows.

        Scope reuse to this iterator. Role markers, user text and tool results
        are context only. A quoted control spelling never changes the mask.
        """
        cache = _PieceCache()
        for messages in conversations:
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError("A training chat must end with an assistant turn.")
            ids = [self.bos_token_id]
            mask: list[bool] = []
            for marker, role, parts in self._chat_parts(messages, cache):
                ids.append(marker)
                mask.append(False)
                start = len(ids)
                for part in parts:
                    ids.extend(part)
                mask.extend([role in SUPERVISED_ROLES] * (len(ids) - start))
            ids.append(self.eos_token_id)
            mask.append(True)
            yield ids, mask

    def token_bytes(self, token: int, *, skip_special_tokens: bool = False) -> bytes:
        """A byte token can end in the middle of a UTF-8 character."""
        if isinstance(token, bool):
            raise ValueError("A Boolean is not a token ID.")
        try:
            token = operator.index(token)
        except TypeError as exc:
            raise ValueError("Token IDs must be integers.") from exc
        if token in self._special_by_id:
            return b"" if skip_special_tokens else self._special_by_id[token].encode("utf-8")
        if 0 <= token < len(self._token_bytes):
            return self._token_bytes[token]
        raise ValueError(f"Token id {token} is outside this vocabulary.")

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        raw = b"".join(self.token_bytes(t, skip_special_tokens=skip_special_tokens) for t in token_ids)
        return raw.decode("utf-8", errors="replace")

    def iter_decode(self, token_ids: Iterable[int], skip_special_tokens: bool = False) -> Iterator[str]:
        """Decode generated tokens without corrupting characters split across IDs."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token in token_ids:
            data = self.token_bytes(token, skip_special_tokens=skip_special_tokens)
            if text := decoder.decode(data):
                yield text
        if tail := decoder.decode(b"", final=True):
            yield tail

    def state(self) -> dict[str, object]:
        state: dict[str, object] = {"version": self.version}
        if self.version == 2 and self._pattern is not _PRETOKEN_V2:
            state["splitter"] = _SHORTEST_SPLITTER if self._shortest else _UNICODE_SPLITTER
        if self.digit_bytes:
            state["digit_bytes"] = True
        state["merges"] = [[left, right] for left, right in self.merges]
        return state

    @classmethod
    def from_state(cls, state: object) -> "ByteBPETokenizer":
        if not isinstance(state, dict) or type(state.get("version")) is not int:
            raise ValueError("Expected a versioned tokenizer state.")
        raw_merges = state.get("merges")
        if not isinstance(raw_merges, list) or not all(isinstance(pair, list) for pair in raw_merges):
            raise ValueError("Tokenizer checkpoint is missing its list of BPE merges.")
        tag = state.get("splitter")
        if "splitter" in state and (state["version"] != 2 or tag not in (_UNICODE_SPLITTER, _SHORTEST_SPLITTER)):
            raise ValueError("Unsupported tokenizer splitter.")
        return cls(raw_merges, version=state["version"], shortest=tag == _SHORTEST_SPLITTER,
                   unicode_v2=tag == _UNICODE_SPLITTER, digit_bytes=state.get("digit_bytes", False))


def learn_bpe(
    pieces: Counter[str], size: int, min_frequency: int = 2, *, version: int = TOKENIZER_VERSION,
    shortest: bool = False, unicode_v2: bool = False,
) -> ByteBPETokenizer:
    """Fit exactly the same merges regardless of the encoder used at inference."""
    minimum = validate_training_options(size, version, min_frequency, shortest=shortest)
    # Release the training index before building the inference lookup.
    merges = _learn_merges(pieces, size - minimum, min_frequency) if size > minimum else []
    return ByteBPETokenizer(merges, version=version, shortest=shortest, unicode_v2=unicode_v2)


def _learn_merges(pieces: Counter[str], budget: int, min_frequency: int) -> list[tuple[int, int]]:
    # Store one linked sequence per unique piece. Positions never move, so
    # leftmost non-overlapping replacements are deterministic even for "aaaa".
    # Each character takes at most four UTF-8 bytes. Use 64-bit offsets only
    # when the upper bound on the number of positions needs them.
    offset = "i" if sum(map(len, pieces)) < 1 << 29 else "q"
    symbols = array("i")
    previous = array(offset)
    following = array(offset)
    # These are references to the original (potentially arbitrary-size) counts.
    multiplicity: list[int] = []
    locations: dict[tuple[int, int], array] = defaultdict(lambda: array(offset))
    weights: Counter[tuple[int, int]] = Counter()
    for piece, count in pieces.items():
        if type(count) is not int or count <= 0:
            raise ValueError("Piece counts must be positive integers.")
        raw = piece.encode("utf-8")
        if len(raw) < 2:
            continue
        start = len(symbols)
        end = start + len(raw)
        symbols.extend(memoryview(raw))
        previous.append(-1)
        previous.extend(range(start, end - 1))
        following.extend(range(start + 1, end))
        following.append(-1)
        multiplicity.extend([count] * len(raw))
        for pos in range(start, end - 1):
            pair = symbols[pos], symbols[pos + 1]
            locations[pair].append(pos)
            weights[pair] += count

    token_bytes = [bytes((value,)) for value in range(BYTE_VOCAB_SIZE)]

    def key(pair: tuple[int, int]) -> tuple[int, bytes, tuple[int, int]]:
        # Preserve the original tie break by expanded bytes, then component IDs.
        return -weights[pair], token_bytes[pair[0]] + token_bytes[pair[1]], pair

    def remove(pos: int) -> None:
        pair = symbols[pos], symbols[following[pos]]
        # Leave the old offset in the packed array. A live position can
        # never regain this pair because either component can only increase.
        weights[pair] -= multiplicity[pos]
        if not weights[pair]:
            del locations[pair], weights[pair]
        changed.add(pair)

    def add(pos: int) -> None:
        pair = symbols[pos], symbols[following[pos]]
        locations[pair].append(pos)
        weights[pair] += multiplicity[pos]
        changed.add(pair)

    heap = [key(pair) for pair, count in weights.items() if count >= min_frequency]
    heapq.heapify(heap)
    merges = []
    while heap and len(merges) < budget:
        negative, _, pair = heapq.heappop(heap)
        if -negative != weights[pair]:
            continue  # Lazy deletion of a priority superseded by a local edit.
        if -negative < min_frequency:
            break
        token_id = len(token_bytes)
        token_bytes.append(token_bytes[pair[0]] + token_bytes[pair[1]])
        merges.append(pair)
        changed: set[tuple[int, int]] = set()
        # The winning pair disappears completely. No new pair can equal it,
        # since every newly created edge includes the new token ID.
        starts = locations.pop(pair)
        del weights[pair]
        # Only equal symbols can overlap. Process those left to right.
        a, b = pair
        for left in sorted(starts) if a == b else starts:
            right = following[left]
            if symbols[left] != a or right == -1 or symbols[right] != b:
                continue  # This edge disappeared during an earlier merge.
            before, after = previous[left], following[right]
            if before != -1 and (symbols[before], symbols[left]) != pair:
                remove(before)
            if after != -1 and (symbols[right], symbols[after]) != pair:
                remove(right)
            symbols[left], symbols[right] = token_id, -1
            following[left] = after
            if after != -1:
                previous[after] = left
                add(left)
            if before != -1:
                add(before)
        for other in changed:
            if weights[other] >= min_frequency:
                heapq.heappush(heap, key(other))
        if len(heap) > 4 * len(weights) + 1000:
            heap = [key(other) for other, count in weights.items() if count >= min_frequency]
            heapq.heapify(heap)
    return merges
