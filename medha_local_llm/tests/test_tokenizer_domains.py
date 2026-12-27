"""Tiny local fixtures for domain splits, license filtering and shared holdouts."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from medha_local_llm.tokenizer_corpus import load_corpus
from scripts import prepare_tokenizer_domains as domains


def tree(prompt, lang):
    reply = None
    for index, text in reversed(list(enumerate([prompt, "answer", "why?", "explanation"]))):
        reply = {"lang": lang, "role": "assistant" if index % 2 else "prompter",
                 "review_result": True, "text": text, "replies": [reply] if reply else []}
    return {"prompt": reply}


class DomainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, records):
        path = self.root / name
        with gzip.open(path, "wt", encoding="utf-8") as target:
            for row in records:
                target.write(json.dumps(row) + "\n")
        return path

    def test_papers_require_cc0_and_keep_versions_together(self):
        def paper(key, license, label):
            return {"id": key, "metadata": {"license": license}, "text": label + "x" * 10000}

        rows = [paper("blocked", "other", "blocked"), paper("0v1", domains.CC0, "first"),
                paper("0v2", domains.CC0, "copy")]
        rows.extend(paper(str(i), domains.CC0, str(i)) for i in range(1, 200))
        split = domains.papers(self.write("sample.gz", rows))
        self.assertEqual((len(split["train"]), len(split["heldout"])), (24, 8))
        self.assertIn(rows[1]["text"], split[domains.split("0")])
        for texts in split.values():
            self.assertNotIn(rows[0]["text"], texts)
            self.assertNotIn(rows[2]["text"], texts)

    def test_only_complete_reviewed_dialogues(self):
        prompt = tree("こんにちは", "ja")["prompt"]
        prompt["replies"].insert(0, {**prompt["replies"][0], "replies": []})
        self.assertEqual(domains.dialogue(prompt, "ja"), ["こんにちは", "answer", "why?", "explanation"])
        for field, value in (("review_result", False), ("deleted", True), ("synthetic", True),
                             ("role", "assistant"), ("lang", "zh"), ("text", " ")):
            self.assertEqual(domains.dialogue({**prompt, field: value}, "ja"), [])

    def test_conversations_split_by_prompt_and_reserve_japanese_and_chinese(self):
        rows = [tree("やあ", "ja"), tree("您好", "zh"), tree("  您好  ", "zh")]
        rows.extend(tree(f"prompt {i}", "en") for i in range(100))
        groups = domains.conversations(self.write("trees.gz", rows))
        for lang in ("chat_ja", "chat_zh"):
            self.assertEqual(list(groups[lang]), ["heldout"])
            self.assertEqual(len(groups[lang]["heldout"]), 1)
        self.assertTrue(set(groups["chat_en"]["train"]).isdisjoint(groups["chat_en"]["heldout"]))

    def test_recipes_share_evaluation_files_and_preserve_control_training(self):
        def base(dest, locales):
            dest.mkdir()
            data = {}
            for lang in ("ja", "zh_CN", "python"):
                data[lang] = {}
                for side in ("train", "heldout"):
                    name = f"{lang}-{side}"
                    (dest / name).write_text(name)
                    data[lang][side] = [name]
            (dest / "manifest.json").write_text(json.dumps(data))

        dest = self.root / "corpus"
        with (patch.object(domains, "build", base),
              patch.object(domains, "translations", side_effect=lambda _, lang: [lang + " data"]),
              patch.object(domains, "papers", return_value={"train": ["study"], "heldout": ["article"]}),
              patch.object(domains, "conversations", return_value={"chat_ja": {"heldout": ["hello"]}})):
            domains.prepare(dest, self.root, self.root, self.root)
        control, uniform, balanced = [load_corpus(dest / f"{name}.json", require_heldout=True)
                                      for name in ("control", "uniform", "balanced")]
        self.assertEqual(control.training_sha256, load_corpus(dest / "manifest.json").training_sha256)
        self.assertEqual(control.heldout_sha256, balanced.heldout_sha256)
        self.assertEqual(uniform.heldout_sha256, balanced.heldout_sha256)
        self.assertNotEqual(uniform.training_sha256, balanced.training_sha256)
        self.assertEqual(load_corpus(dest / "uniform.json", balance="ja-zh-code").training_sha256,
                         balanced.training_sha256)

    def test_transfer_catalogs_do_not_change_training_or_reuse_lines(self):
        dest = self.root / "data"
        dest.mkdir()
        (dest / "train").write_text("one\nold entry", encoding="utf-8")
        (dest / "held").write_text("other", encoding="utf-8")
        (dest / "uniform.json").write_text(json.dumps({"code": {"train": ["train"], "heldout": ["held"]}}))
        for lang in ("ml", "ta", "ar", "ja", "zh_CN"):
            directory = self.root / lang / "LC_MESSAGES"
            directory.mkdir(parents=True)
            for name in ("gtk30", "gtk30-properties", "glib20"):
                (directory / (name + ".mo")).touch()

        def catalog(stream):
            lang = Path(stream.name).parents[1].name
            return type("Catalog", (), {"_catalog": {
                "A": "old   entry", "B": "other", "C": lang, "D": "D", "E": lang,
            }})

        with patch.object(domains.gettext, "GNUTranslations", side_effect=catalog):
            domains.add_transfer(dest, self.root)
        before = load_corpus(dest / "uniform.json", require_heldout=True)
        after = load_corpus(dest / "transfer.json", require_heldout=True)
        self.assertEqual(before.training_sha256, after.training_sha256)
        self.assertEqual([doc.text.strip() for doc in after.heldout], ["other", "ml", "ta", "ar", "ja", "zh_CN"])
