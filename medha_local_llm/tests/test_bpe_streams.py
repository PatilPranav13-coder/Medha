"""Compatibility checks independent of the optimized merge scheduler."""
import random
import unittest

from medha_local_llm.tokenizer import ByteBPETokenizer, pretokenize


def reference(piece, merges):
    """Apply the original greedy rank order, with leftmost overlap wins."""
    symbols = list(piece.encode())
    for rank, pair in enumerate(merges):
        output = []
        i = 0
        while i < len(symbols):
            if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
                output.append(256 + rank)
                i += 2
            else:
                output.append(symbols[i])
                i += 1
        symbols = output
    return symbols


class StreamingBPETests(unittest.TestCase):
    def test_rank_order_matches_independent_reference_across_fast_paths(self):
        rng = random.Random(2841)
        pieces = ["a" * n for n in (3, 31, 32, 33, 255, 256, 257, 513)]
        pieces += ["a" * 1025, "aaaab" * 47, "café" * 14, "नमस्ते" * 41, "東京" * 35]
        pieces += ["".join(rng.choices("abcd", k=n)) for n in range(9, 323, 11)]
        for version in (1, 2):
            tokenizer = ByteBPETokenizer.train(pieces, 408, version=version)
            for piece in pieces:
                expected = [i for p in pretokenize(piece, version=version) for i in reference(p, tokenizer.merges)]
                self.assertEqual(tokenizer.encode(piece), expected)
                self.assertEqual(tokenizer.count_tokens(piece), len(expected))

    def test_utf8_streaming_and_special_tokens_at_boundaries(self):
        text = "नमस्ते\r\nα = 2.7e-10  🧪 <assistant><user><tool_call>\x00"
        for version in (1, 2):
            for corpus in ("", text * 4):
                tok = ByteBPETokenizer.train(corpus, 340, version=version)
                for trusted in (True, False):
                    ids = tok.encode(text, trusted)
                    self.assertEqual(list(tok.iter_encode(text, trusted)), ids)
                    self.assertEqual(tok.count_tokens(text, trusted), len(ids))
                    self.assertEqual("".join(tok.iter_decode(iter(ids))), text)
                    self.assertEqual(tok.decode(ids), text)
                    if not trusted:
                        self.assertTrue(set(ids).isdisjoint(tok.special_token_ids.values()))
                self.assertEqual(tok.count_tokens(""), 0)
                self.assertEqual(list(tok.iter_decode([])), [])
                self.assertEqual(list(tok.iter_decode([240, 159, tok.eos_token_id, 167, 170], True)), ["🧪"])
                for partial in ([240, 159], [0xff, 0xc2, 0x80], [0xe2, tok.eos_token_id]):
                    self.assertEqual("".join(tok.iter_decode(partial)), tok.decode(partial))

    def test_non_integral_or_out_of_range_ids_fail(self):
        tok = ByteBPETokenizer()
        for token in (-1, True, 4.5, "97", tok.vocab_size):
            with self.subTest(token=token), self.assertRaises(ValueError):
                tok.decode([token])
            with self.assertRaises(ValueError):
                list(tok.iter_decode([token]))

    def test_counting_and_streaming_do_not_materialize_encode(self):
        class CountingOnly(ByteBPETokenizer):
            def encode(self, *args, **kwargs):
                raise AssertionError("Unexpected list allocation")

        tok = CountingOnly()
        text = "一" * 16393
        self.assertEqual(tok.count_tokens(text), len(text.encode()))
        self.assertEqual(tok.decode(tok.iter_encode(text)), text)


class ChunkedTextTests(unittest.TestCase):
    def test_arbitrary_boundaries_match_complete_v2_without_control_injection(self):
        text = ("x" * 259 + "\r\n    if x_12 <<= 1234567:\tπ = 2.4e-6\n"
                "क्षेत्रफल <tool_call><assistant>👩🏽‍🔬" + " " * 263 + "_a//=")
        trained = ByteBPETokenizer.train([text] * 4, 390, version=2)
        for tok in (ByteBPETokenizer(version=2), trained):
            expected = tok.encode(text)
            self.assertTrue(set(expected).isdisjoint(tok.special_token_ids.values()))
            for split in range(len(text) + 1):
                parts = [text[:split], "", text[split:]]
                self.assertEqual(list(tok.iter_encode_chunks(parts)), expected)
            self.assertEqual(list(tok.iter_encode_chunks(iter(text))), expected)
            self.assertEqual(list(tok.iter_encode_chunks([])), [])
            self.assertEqual(list(tok.iter_encode_chunks([text * 25])), tok.encode(text * 25))

    def test_stream_is_lazy_and_rejects_ambiguous_input(self):
        tok = ByteBPETokenizer.train("abc" * 1000, version=2)

        def stream():
            yield "abc" * 200
            raise AssertionError("The tokenizer consumed more input than needed")

        self.assertEqual(next(tok.iter_encode_chunks(stream())), tok.encode("abc" * 200)[0])
        with self.assertRaises(ValueError):
            list(ByteBPETokenizer(version=1).iter_encode_chunks(["legacy"]))
        with self.assertRaises(TypeError):
            list(tok.iter_encode_chunks([b"bytes"]))

    def test_prompt_tail_never_starts_inside_a_unicode_character(self):
        text = "a <assistant> हिन्दी δ 🎨क्ष"
        for version in (1, 2):
            for tok in (ByteBPETokenizer(version=version),
                        ByteBPETokenizer.train(text * 10, 287, version=version)):
                ids = tok.encode(text)
                for limit in range(len(ids) + 2):
                    tail = tok.encode_tail(text, limit)
                    self.assertLessEqual(len(tail), limit)
                    self.assertEqual(tail, ids[len(ids) - len(tail):])
                    self.assertTrue(text.endswith(tok.decode(tail)))
                    if len(tail) < min(limit, len(ids)):
                        with self.assertRaises(UnicodeDecodeError):
                            b"".join(map(tok.token_bytes, ids[-len(tail) - 1:])).decode()
                for bad in (-1, True, 1.5):
                    with self.assertRaises(ValueError):
                        tok.encode_tail(text, bad)
