"""The multilingual profile changes segmentation only for newly tagged vocabularies."""
import itertools
import json
import random
import unittest
from functools import lru_cache

from medha_local_llm.tokenizer import ByteBPETokenizer, pretokenize, special_tokens


def minimum_length(piece, tokenizer):
    """Independent small oracle. Try every ordinary token at each byte position."""
    words = [tokenizer.token_bytes(i) for i in range(tokenizer.pad_token_id)]
    raw = piece.encode()

    @lru_cache(None)
    def visit(pos):
        if pos == len(raw):
            return 0
        return 1 + min(visit(pos + len(word)) for word in words if raw.startswith(word, pos))

    return visit(0)


class ShortestTests(unittest.TestCase):
    def test_locally_preferred_pair_can_block_two_better_pairs(self):
        merges = [(98, 99), (97, 98), (99, 100)]
        ranked = ByteBPETokenizer(merges, version=2, unicode_v2=True)
        shortest = ByteBPETokenizer(merges, version=2, shortest=True)
        self.assertEqual(ranked.encode("abcd"), [97, 256, 100])
        self.assertEqual(shortest.encode("abcd"), [257, 258])
        self.assertEqual(shortest.encode("abc"), [257, 99])  # Longest first on a tie.
        self.assertEqual(shortest.special_token_ids, ranked.special_token_ids)
        for tok, tag in ((ranked, "unicode"), (shortest, "unicode-shortest")):
            self.assertEqual(tok.state()["splitter"], tag)
            restored = ByteBPETokenizer.from_state(json.loads(json.dumps(tok.state())))
            self.assertEqual(restored.state(), tok.state())
            self.assertEqual(restored.encode("abcd"), tok.encode("abcd"))
        with self.assertRaisesRegex(ValueError, "splitter"):
            ByteBPETokenizer.from_state({"version": 1, "splitter": "unicode-shortest", "merges": []})
        with self.assertRaisesRegex(ValueError, "version 2"):
            ByteBPETokenizer.train("abc", version=1, shortest=True)

    def test_every_short_path_matches_exhaustive_cost(self):
        # Check both sub-four-byte tokens and longer entries sharing a prefix.
        rng = random.Random(51)
        words = ["aabb", "aaaabbb", "aaaaabb", "aaab", "aaaa", "aa", "aabaa", "abb", "bab",
                 "മലയാളം", "தமிழ்", "العَرَبِيَّة", "日本語", "汉语", "abc", "a\u200cb"]
        words.extend("".join(rng.choices("ab日مള", k=6)) for _ in range(18))
        ranked = ByteBPETokenizer.train(words * 2, 430, version=2, unicode_v2=True)
        tok = ByteBPETokenizer.train(words * 2, 430, version=2, shortest=True)
        self.assertEqual(ranked.merges, tok.merges)
        words.extend("".join(t) for t in itertools.product("ab", repeat=7))
        words.extend("".join(rng.choices("ab日مള", k=7)) for _ in range(20))
        for word in words:
            expected = sum(minimum_length(p, tok) for p in pretokenize(word, version=2, unicode_v2=True))
            self.assertEqual(tok.count_tokens(word), expected)
            self.assertLessEqual(expected, ranked.count_tokens(word))
            self.assertEqual(tok.decode(tok.encode(word)), word)

    def test_piece_boundaries_streams_and_controls(self):
        # Even a manually supplied merge for a newline must respect the splitter.
        self.assertEqual(ByteBPETokenizer([(97, 10)], shortest=True).encode("a\n"), [97, 10])
        text = " മലയാളം தமிழ் العَرَبِيَّة 日本語 中文 👩🏽‍🔬\t \r\n" + "".join(special_tokens())
        tok = ByteBPETokenizer.train([text] * 4, 420, shortest=True)
        text = text * 5
        plain = tok.encode(text)
        self.assertEqual(list(tok.iter_encode_chunks(iter(text))), plain)
        self.assertEqual("".join(tok.iter_decode(plain)), text)
        self.assertTrue(set(plain).isdisjoint(tok.special_token_ids.values()))
        self.assertEqual(tok.encode_chat([{"role": "user", "content": text}]),
                         [tok.bos_token_id, tok.special_token_ids["<user>"], *plain, tok.eos_token_id])
        self.assertEqual(tok.encode("<user>", allow_special_tokens=True), [tok.special_token_ids["<user>"]])
        self.assertEqual(ByteBPETokenizer.train(text, 271, shortest=True).encode(text), list(text.encode()))
