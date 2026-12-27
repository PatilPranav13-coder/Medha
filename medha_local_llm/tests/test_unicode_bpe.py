"""Independent full recount oracle, checkpoint compatibility and Unicode splits."""
import json
import random
import sys
import unicodedata
import unittest
from collections import Counter

from medha_local_llm.tokenizer import (
    TOKENIZER_VERSION, ByteBPETokenizer, learn_bpe, pretokenize, special_tokens,
)


def recount(pieces, size, version, threshold):
    """Intentionally rebuild every pair after every merge, only on tiny inputs."""
    raw = [bytes([i]) for i in range(256)]
    words = [list(piece.encode()) for piece, n in pieces.items() for _ in range(n)]
    merges = []
    while len(raw) + len(special_tokens(version)) < size:
        counts = Counter(pair for word in words for pair in zip(word, word[1:]))
        if not counts:
            break
        a, b = min(counts, key=lambda pair: (-counts[pair], raw[pair[0]] + raw[pair[1]], pair))
        if counts[a, b] < threshold:
            break
        merges.append((a, b))
        for word in words:
            i = 0
            while i + 1 < len(word):
                if word[i:i + 2] == [a, b]:
                    word[i:i + 2] = [len(raw)]
                i += 1
        raw.append(raw[a] + raw[b])
    return merges


class UnicodeBPETests(unittest.TestCase):
    def test_space_marks_and_join_controls_stay_with_the_word(self):
        for word in ("cafe\u0301", "a\u20dd", "हिन्दी", "मराठी", "क्षे\u200dत्र", "বাংলা", "தமிழ்",
                     "മലയാളം", "ਪੰਜਾਬੀ", "ગુજરાતી", "తెలుగు", "ಕನ್ನಡ", "සිංහල", "ไทย้",
                     "ພາສາລາວ", "မြန်မာ", "ភាសាខ្មែរ", "བོད", "نَصّ", "עִבְרִית",
                     "می\u200cروم", "ش\u200dكل", "か\u3099", "漢字", "한글", "Ελλα\u0301δα",
                     "ма\u0301ма", "a\U0001d165", "𐐀\U0001e000"):
            with self.subTest(word=word):
                self.assertEqual(list(pretokenize("X  " + word + "\r\n\t" + word)),
                                 ["X", " ", " " + word, "\r\n", "\t", word])
        tok = ByteBPETokenizer.train(" hello" * 8)
        self.assertEqual(len(tok.encode(" hello")), 1)
        self.assertEqual(list(pretokenize("x \t  y  \n   ")), ["x", " ", "\t", " ", " y", "  ", "\n", "   "])

    def test_every_unicode_mark_extends_a_letter(self):
        for codepoint in range(sys.maxunicode + 1):
            mark = chr(codepoint)
            if unicodedata.category(mark).startswith("M"):
                word = " a" + mark + "b"
                self.assertEqual(list(pretokenize(word)), [word], f"U+{codepoint:04X}")

    def test_emoji_code_and_stream_lookahead(self):
        emoji = ["👩🏽‍🔬", "🇮🇳", "❤️", "👨‍👩‍👧‍👦"]
        self.assertEqual(list(pretokenize("".join(emoji))), emoji)
        text = "x" * 255 + "a\u0301" + " " * 256 + "क्षेत्र\r\n" + "".join(emoji) + "v_5**=0.125"
        parts = list(pretokenize(text))
        self.assertEqual(parts[:4], ["x" * 255, "a\u0301", " " * 255, " क्षेत्र"])
        self.assertEqual("".join(parts), text)
        self.assertLessEqual(max(map(len, parts)), 256)
        vocab = ByteBPETokenizer.train([text] * 5)
        for n in (1, 2, 3, 127, 255, 256, 257, 512):
            self.assertEqual(list(vocab.iter_encode_chunks(text[i:i+n] for i in range(0, len(text), n))),
                             vocab.encode(text))
        for literal in special_tokens():
            self.assertTrue(set(vocab.encode(" " + literal)).isdisjoint(vocab.special_token_ids.values()))

    def test_untagged_v2_has_its_own_frozen_splitter(self):
        # Produced by de19746. The manual merge table below also exercises a
        # boundary which the original v2 trainer would never have crossed.
        legacy = {"version": 2, "merges": [[224, 164], [104, 105], [101, 114], [115, 258], [117, 259],
                  [141, 256], [261, 175], [262, 256], [263, 190], [149, 224], [265, 165], [266, 264], [217, 144], [256, 267]]}
        old = ByteBPETokenizer.from_state(legacy)
        self.assertEqual(old.state(), legacy)
        self.assertEqual(old.encode(" hi hi क्या x\u0650 <user>"),
                         [32, 257, 32, 257, 32, 269, 32, 120, 268, 32, 60, 260, 62])
        self.assertEqual(old.encode_chat([{"role": "user", "content": " hi hi"}]), [271, 274, 32, 257, 32, 257, 272])
        old = ByteBPETokenizer.from_state({"version": 2, "merges": [[32, 97]]})
        self.assertEqual(list(old.iter_encode_chunks([" a"] * 250)), [32, 97] * 250)
        fresh = ByteBPETokenizer([(32, 97)])
        self.assertEqual(TOKENIZER_VERSION, fresh.version)
        self.assertEqual(fresh.version, 3)
        self.assertEqual(ByteBPETokenizer.from_state(json.loads(json.dumps(fresh.state()))).encode(" a"), [256])
        for version, marker in ((1, "unicode"), (2, None), (2, "future")):
            with self.assertRaisesRegex(ValueError, "splitter"):
                ByteBPETokenizer.from_state({"version": version, "splitter": marker, "merges": []})

    def test_minimum_vocabulary_and_validation(self):
        for version, minimum in ((1, 262), (2, 271), (3, 271)):
            for size in (True, 0, minimum - 1, minimum + 0.5, "512", 131073):
                with self.assertRaisesRegex(ValueError, f"vocab_size.*{minimum}"):
                    ByteBPETokenizer.train("aa", size, version=version)
                with self.assertRaisesRegex(ValueError, "vocab_size"):
                    learn_bpe(Counter({"a": 3}), size, version=version)
            vocab = ByteBPETokenizer.train("abc " * 8, minimum, version=version)
            self.assertEqual(vocab.vocab_size, minimum)
            self.assertEqual(vocab.encode("🙂"), list("🙂".encode()))
            with self.assertRaisesRegex(ValueError, "min_frequency"):
                ByteBPETokenizer.train("", minimum, 0, version=version)
        with self.assertRaisesRegex(ValueError, "positive integers"):
            learn_bpe(Counter({"abc": -1}), 300)

    def test_packed_postings_skip_stale_edges_and_preserve_large_counts(self):
        pieces = Counter({"aababbaba": 5, "abababababab": 8, "babaaaab": 3, "abcаб": 6})
        for threshold in (1, 3, 9, 21):
            expected = recount(pieces, 315, 2, threshold)
            self.assertEqual(learn_bpe(pieces, 315, threshold).merges, expected)
            # Positions are packed integers, frequency weights must remain unbounded.
            scale = 1 << 70
            heavy = Counter({word: n * scale for word, n in reversed(pieces.items())})
            self.assertEqual(learn_bpe(heavy, 315, threshold * scale).merges, expected)

    def test_incremental_training_matches_full_recount_with_overlaps_ties_and_weights(self):
        rng = random.Random(7722)
        fixtures = [Counter({"aaaaaaa": 3, "abababa": 3, "bababa": 2, "x": 100}),
                    Counter({"baaab": 1, "bbb": 3, "bbc": 4, "bbbbbb": 1})]
        for _ in range(24):
            fixtures.append(Counter({"".join(rng.choices("aabéक🙂", k=rng.randrange(1, 14))):
                                     rng.randint(1, 4) for _ in range(6)}))
        for version in (1, 2, 3):
            for pieces in fixtures:
                threshold = rng.randrange(1, 5)
                expected = recount(pieces, 315, version, threshold)
                self.assertEqual(learn_bpe(pieces, 315, threshold, version=version).merges, expected)
