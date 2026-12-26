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
