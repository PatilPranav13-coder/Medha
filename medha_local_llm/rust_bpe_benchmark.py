"""Optional offline comparison of Rust BPE and native Medha merge execution.

Only the merge implementation changes. Both paths use the same lexical
boundaries, byte alphabet IDs and Medha-trained merge ranks. No separate
tokenizer assets, special-token matching or text normalization are involved.
"""
from __future__ import annotations

if __package__:
    from .tokenizer import BYTE_VOCAB_SIZE, ByteBPETokenizer, pretokenize
else:  # Support unittest discovery from the model folder.
    from tokenizer import BYTE_VOCAB_SIZE, ByteBPETokenizer, pretokenize


TOKENIZERS_VERSION = "0.22.1"
# The Rust model operates on Unicode scalars. Represent each byte as a
# different private-use scalar so a merge can start inside a UTF-8 character.
_ALPHABET = "".join(chr(0xE000 + i) for i in range(BYTE_VOCAB_SIZE))


class RustBPE:
    """In-memory benchmark adapter for a native merge table."""

    def __init__(self, tokenizer: ByteBPETokenizer) -> None:
        try:
            import tokenizers
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"Offline Rust comparison requires tokenizers=={TOKENIZERS_VERSION}.") from exc
        if tokenizers.__version__ != TOKENIZERS_VERSION:
            raise RuntimeError(f"Offline Rust comparison requires tokenizers=={TOKENIZERS_VERSION}.")

        self._version = tokenizer.version
        strings = list(_ALPHABET)
        merges: list[tuple[str, str]] = []
        for left, right in tokenizer.merges:
            a, b = strings[left], strings[right]
            merges.append((a, b))
            strings.append(a + b)
        vocab = {token: index for index, token in enumerate(strings)}
        if len(vocab) != len(strings):
            # A string-keyed vocabulary would silently overwrite one of the
            # IDs if two merge paths represented the same bytes.
            raise ValueError("Ambiguous byte sequences in the native merge table.")
        # Match the native per-call cache lifetime. Calling the model directly
        # also avoids the pretokenized batch API's optional NumPy dependency.
        self._model = tokenizers.models.BPE(vocab=vocab, merges=merges, cache_capacity=0)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        cache: dict[str, list[int]] = {}
        for piece in pretokenize(text, version=self._version):
            values = cache.get(piece)
            if values is None:
                # Latin-1 provides an identity mapping from bytes to translation
                # indices. The actual text encoding remains lossless UTF-8.
                scalars = piece.encode("utf-8").decode("latin-1").translate(_ALPHABET)
                values = [token.id for token in self._model.tokenize(scalars)]
                if len(cache) < 4096 and len(piece) <= 128:
                    cache[piece] = values
            ids.extend(values)
        return ids
