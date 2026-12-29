"""CPU-only parity tests for the optional Rust merge engine."""
from __future__ import annotations

import random
import sys
import unittest
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from unittest.mock import patch

try:
    from medha_local_llm.rust_bpe_benchmark import TOKENIZERS_VERSION, RustBPE
    from medha_local_llm.tokenizer import ByteBPETokenizer, special_tokens
except ModuleNotFoundError:
    from rust_bpe_benchmark import TOKENIZERS_VERSION, RustBPE
    from tokenizer import ByteBPETokenizer, special_tokens


try:
    AVAILABLE = version("tokenizers") == TOKENIZERS_VERSION
except PackageNotFoundError:
    AVAILABLE = False


class OptionalDependencyTests(unittest.TestCase):
    def test_missing_or_unpinned_runtime_cannot_fake_a_rust_measurement(self):
        native = ByteBPETokenizer(version=2)
        for wrong in (None, SimpleNamespace(__version__="0.0.0")):
            with patch.dict(sys.modules, {"tokenizers": wrong}):
                with self.assertRaisesRegex(RuntimeError, "tokenizers=="):
                    RustBPE(native)


@unittest.skipUnless(AVAILABLE, f"Optional tokenizers=={TOKENIZERS_VERSION} environment required")
class RustParityTests(unittest.TestCase):
    def test_utf8_byte_ids_even_for_text_in_private_use_range(self):
        native = ByteBPETokenizer(version=2)
        text = "\x00 \r\n" + "".join(chr(i) for i in range(256)) + "\ue000\ue010\ue0ff नमस्ते 🧑🏽‍🔬"
        self.assertEqual(RustBPE(native).encode(text), list(text.encode("utf-8")))

    def test_native_ids_match_for_code_numbers_math_and_unseen_unicode(self):
        examples = [
            "def speed_2(t):\r\n\treturn 1.00234e-09 * t**2 + max(t, 2)\n",
            "    नमस्ते विज्ञान | १२३४५.६७ | Δx ≤ 0.02 m² s⁻²\n",
            "aaa aaa aaaaaaa abababa ababa \n\n   __init__",
            "".join(special_tokens(2)),
        ]
        rng = random.Random(157)
        for revision in (1, 2):
            native = ByteBPETokenizer.train(examples * 5, vocab_size=512, version=revision)
            rust = RustBPE(native)
            cases = examples + ["", "未見 ∫ 🦄\x00x\u0301", "x" * 1025, "9" * 4096]
            cases.extend("".join(rng.choices("aabb0.98_≤\r\n ती🚀", k=93)) for _ in range(20))
            for text in cases:
                encoded = rust.encode(text)
                self.assertEqual(encoded, native.encode(text))
                self.assertEqual(native.decode(encoded), text)
                self.assertTrue(set(encoded).isdisjoint(native.special_token_ids.values()))

    def test_byte_merges_cannot_cross_the_native_lexical_boundaries(self):
        native = ByteBPETokenizer([(ord("a"), ord("1")), (ord("\n"), ord(" "))], version=2)
        self.assertEqual(RustBPE(native).encode("a1\n "), list(b"a1\n "))

    def test_ambiguous_merge_paths_are_rejected(self):
        native = ByteBPETokenizer([(97, 98), (98, 99), (256, 99), (97, 257)], version=2)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            RustBPE(native)
