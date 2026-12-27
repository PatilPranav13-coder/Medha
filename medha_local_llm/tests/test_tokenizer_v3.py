"""Exercise v3 boundaries, replay, and benchmark failure modes without network access."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from medha_local_llm.tokenizer import ByteBPETokenizer, pretokenize, special_tokens
from medha_local_llm.tokenizer_corpus import Corpus, Document
from scripts.check_tokenizer_v3 import compare
from scripts.compare_tokenizer_v3 import PROFILES, measure
from scripts.prepare_tokenizer_v3 import LANGUAGES, write_manifests


class VersionThreeTests(unittest.TestCase):
    def test_original_versions_and_tagged_v2_are_distinct(self):
        text = "the cat தமிழ் বাংলা नमस्ते"
        for v in (1, 2):
            self.assertEqual(list(pretokenize("the cat", version=v)), ["the", " ", "cat"])
            self.assertNotIn("தமிழ்", list(pretokenize(text, version=v)))
            self.assertNotIn("splitter", ByteBPETokenizer.train(text, version=v).state())
        self.assertEqual(list(pretokenize(text)), ["the", " cat", " தமிழ்", " বাংলা", " नमस्ते"])
        self.assertEqual(list(pretokenize(text, version=2, unicode_v2=True)), list(pretokenize(text)))
        self.assertEqual(list(pretokenize("a  => fn(x):\r\n \t v_1234")),
                         ["a", " ", " =>", " fn", "(", "x", "):", "\r\n", " ", "\t", " v", "_", "123", "4"])
        for marker in (None, "unicode", "unicode-shortest"):
            with self.assertRaisesRegex(ValueError, "splitter"):
                ByteBPETokenizer.from_state({"version": 3, "merges": [], "splitter": marker})
        with self.assertRaisesRegex(ValueError, "unicode_v2"):
            ByteBPETokenizer(version=3, unicode_v2=True)

    def test_shortest_and_checkpoint_replay(self):
        pairs = [(98, 99), (97, 98), (99, 100), (32, 97)]
        for options, expected in (({"version": 2}, [32, 97, 256, 100]),
                                  ({"version": 2, "unicode_v2": True}, [259, 256, 100]),
                                  ({"version": 2, "shortest": True}, [259, 256, 100]),
                                  ({"version": 3}, [259, 256, 100])):
            tok = ByteBPETokenizer(pairs, **options)
            restored = ByteBPETokenizer.from_state(json.loads(json.dumps(tok.state())))
            self.assertEqual(restored.encode(" abcd"), expected)
            self.assertEqual(restored.state(), tok.state())
            self.assertEqual(restored.encode("abcd"), [257, 258] if options.get("shortest")
                             or tok.version == 3 else [97, 256, 100])

    def test_chunked_punctuation_marks_emoji_and_controls(self):
        text = (" " * 257 + "!?" * 300 + "   x = " + "a" * 255 + "e\u0301" + "\n" +
                "தமிழ் বাংলা 👩🏽‍🚀 ☕️ می\u200cروم क्षे\u200dत्र " + "".join(special_tokens())) * 5
        tok = ByteBPETokenizer.train(text, vocab_size=450)
        self.assertEqual(tok.version, 3)
        self.assertEqual(tok.state().keys(), {"version", "merges"})
        expected = tok.encode(text)
        self.assertEqual(tok.decode(expected), text)
        self.assertFalse(set(expected).intersection(tok.special_token_ids.values()))
        for n in (1, 3, 255, 256, 257, 4096):
            self.assertEqual(list(tok.iter_encode_chunks(text[i:i+n] for i in range(0, len(text), n))), expected)
        control = tok.special_token_ids
        self.assertEqual([i for i in tok.encode_fim(text, text) if i in control.values()],
                         [tok.bos_token_id, control["<pre>"], control["<suf>"], control["<mid>"]])
        self.assertEqual([i for i in tok.encode_chat([{"role": "tool", "content": text}]) if i in control.values()],
                         [tok.bos_token_id, control["<tool_result>"], tok.eos_token_id])

    def test_fitted_prefixes_are_independent_fits_and_never_underfill(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            corpus = Corpus([Document("a", "x => தமிழ் नमस्ते عربى mountain electric pressure breeze formula " * 5, 2, path / "train")],
                            [Document("a", "the cat தமிழ் <user>", 1, path / "test")], "digest")
            for profile, version in PROFILES.items():
                corpus.shortest = profile == "v2-shortest"
                fitted = corpus.fit(290, version=version)
                reports = measure(corpus, fitted, path, (271, 277, 290))
                for size in (271, 277, 290):
                    self.assertEqual(json.loads((path / f"{size}.vocab").read_bytes()),
                                     corpus.fit(size, version=version).state())
                    self.assertEqual(reports[str(size)]["round_trips"], 1)
                with self.assertRaisesRegex(ValueError, "cannot supply"):
                    measure(corpus, fitted, path, (512,))

    def test_gate_checks_both_metrics_and_matched_data(self):
        groups = {prefix + lang: {"chars": 100, "tokens": 10}
                  for lang in LANGUAGES for prefix in ("", "flores_")}
        groups["python"] = {"chars": 1000, "tokens": 100}
        reports = {p: dict(profile=p, training="same", heldout="same",
                           sizes={"8192": dict(round_trips=len(groups), groups=copy.deepcopy(groups))})
                   for p in PROFILES}
        target = reports["v3"]["sizes"]["8192"]
        target["groups"]["python"]["tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "both metrics"):
            compare(reports, (8192,))
        target["groups"]["ta"]["tokens"] -= 1
        self.assertEqual(len(compare(reports, (8192,))), len(groups) + 1)
        variant = dict(reports["v3"], training="other")
        self.assertEqual(compare(reports, (8192,), extra={"other": variant})[0][-1], "other")
        with self.assertRaisesRegex(ValueError, "same data"):
            compare(reports, (8192,), extra={"other": dict(variant, heldout="changed")})
        target["round_trips"] -= 1
        with self.assertRaisesRegex(ValueError, "round trips"):
            compare(reports, (8192,))
        reports["v2"]["training"] = "changed"
        with self.assertRaisesRegex(ValueError, "same data"):
            compare(reports, (8192,))

    def test_secondary_manifest_never_changes_the_baseline_or_heldout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = {k: {"weight": 3, "heldout": ["eval"], "train": ["train"]} for k in LANGUAGES}
            write_manifests(root, manifest)
            self.assertEqual(json.loads((root / "manifest.json").read_bytes()), manifest)
            self.assertEqual(json.loads((root / "han3.json").read_bytes())["ja"]["weight"], 9)
            other = json.loads((root / "han.json").read_bytes())
            for key, entry in other.items():
                self.assertEqual(entry["weight"], 6 if key in {"ja", "zh_CN"} else 3)
                self.assertEqual(entry["heldout"], manifest[key]["heldout"])
