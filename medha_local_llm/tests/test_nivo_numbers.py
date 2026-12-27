"""Split hygiene, guarded evaluation and real checkpoint training on small fixtures."""
import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from medha_local_llm import app, nivo_numbers as numbers, train
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.tokenizer import ByteBPETokenizer
from scripts import eval_nivo_languages, prepare_nivo_mix as mix


class NumberDataTests(unittest.TestCase):
    def test_frozen_counts_and_splits(self):
        rows = numbers.training_rows()
        self.assertEqual(len(rows), len({train.prompt_key(row) for row in rows}))
        tests = numbers.probes()
        self.assertEqual({k: len(v) for k, v in tests["original_68"].items()},
                         {"python_2digit": 36, "equation_2digit": 32})
        self.assertEqual({k: len(v) for k, v in tests["extended"].items()},
                         {"lists": 224, "affine_2digit": 84, "chat": 27, "corrections": 28})
        self.assertFalse(set(numbers.UNSEEN + numbers.VALID).intersection(numbers.VALUES))

    def test_decimal_profile_is_opt_in_and_persists(self):
        tok = ByteBPETokenizer.train(" 12 34 hi नमस्ते" * 10, 320, version=3)
        before = tok.state()
        self.assertNotIn("digit_bytes", before)
        self.assertEqual(len(tok.encode("12")), 1)
        profile = ByteBPETokenizer.from_state({**before, "digit_bytes": True})
        restored = ByteBPETokenizer.from_state(profile.state())
        self.assertEqual(restored.encode("12"), [49, 50])
        self.assertEqual(restored.special_token_ids, tok.special_token_ids)
        self.assertEqual(restored.merges, tok.merges)
        self.assertEqual(tok.state(), before)
        message = "12.34 <assistant> नमस्ते"
        self.assertEqual(restored.decode(restored.encode(message)), message)
        self.assertEqual(restored.encode(message), list(restored.iter_encode_chunks(["1", "2.", "34 <assistant> नमस्ते"])))
        self.assertNotIn(restored.special_token_ids["<assistant>"], restored.encode(message))
        for version, value in [(1, True), (2, True), (3, 1), (3, "true")]:
            with self.assertRaises(ValueError):
                ByteBPETokenizer.from_state({"version": version, "merges": [], "digit_bytes": value})

    def test_follow_up_remains_disjoint(self):
        rows = numbers.training_rows(consolidate=True)
        self.assertEqual(len(rows), len({train.prompt_key(row) for row in rows}))
        self.assertTrue(any("Please give my latest value." == row[-2]["content"] for row in rows))

    def test_rejects_training_on_questions_answers_or_numbers(self):
        case = numbers.probes()["original_68"]["python_2digit"][0]
        for row, reason in ((dialogue(case[0]["content"], "Wrong"), "Question"),
                            (dialogue("other", case[-1]["content"]), "Target"),
                            (dialogue("some value", "16 V"), "reserved number"),
                            (dialogue("Use 26V", "ok"), "reserved number")):
            with self.assertRaisesRegex(ValueError, reason):
                numbers.validate([row])

    def test_corrections_require_both_orderings(self):
        first = numbers.correction(12, 23, first=True, test=True)
        last = numbers.correction(12, 23, first=False, test=True)
        self.assertEqual(first[:-2], last[:-2])
        self.assertNotEqual(first[-2], last[-2])
        self.assertEqual([first[-1]["content"], last[-1]["content"]], ["12 V", "23 V"])

    def test_only_expected_list_program_structure_passes(self):
        expected = numbers.lists(27, test=True)[2][-1]["content"]
        self.assertTrue(numbers.same_list_ast("def solve(xs): return sum(1 for x in xs if x>27)", expected))
        for candidate in (expected + "danger()", "@decorator\n" + expected, expected.replace(">", ">="),
                          expected.replace("27", "72"), "broken(", "x"*300, expected.replace("sum", "max")):
            self.assertFalse(numbers.same_list_ast(candidate, expected))

    def test_deduplication_and_multi_turn_leakage(self):
        a = dialogue("café now", "Yes")
        b = dialogue("cafe\u0301  now", "Yes")
        self.assertEqual(train.distinct_chats([a, b]), [a])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            train.distinct_chats([a, dialogue("café now", "No")])
        with self.assertRaisesRegex(ValueError, "share"):
            train.check_splits([a + dialogue("then?", "ok")], [b])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            train.check_splits([dialogue("other", "yes")], [a, b])

    def test_source_filter_and_split_stability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = {"publisher_license": "CC0-1.0", "publisher_license_url": mix.CC0,
                    "license": "Public domain " + mix.CC0, "authors": "A", "title": "T", "url": "local"}
            paper = {"id": "123v1", "metadata": meta, "text": "Some example"}
            with gzip.open(root / "data.gz", "wt") as output:
                for item in (paper, dict(paper, id="456", text="SOME  Example"),
                             dict(paper, id="789", text="not allowed", metadata=dict(meta, publisher_license="other"))):
                    output.write(json.dumps(item) + "\n")
            summary = mix.build(root / "build", [mix.papers([root / "data.gz"])])
            self.assertEqual(summary["counts"], {"papers-en/" + mix.partition("arxiv:123"): 1, "dropped": 1})


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.pt"
        self.vocab = ByteBPETokenizer.train(" in Python 1 2" * 4, 300, version=3)
        self.net = MedhaTransformer(ModelConfig(self.vocab.vocab_size, n_embed=16, n_layers=1, n_heads=4,
                                                block_size=192, dropout=0))
        save_checkpoint(self.source, self.net, self.vocab)

    def test_api_rejects_instead_of_truncating(self):
        with patch.object(app, "get_model", return_value=(self.net, self.vocab)):
            with self.assertRaises(app.HTTPException) as raised:
                app.chat(app.ChatRequest(message="z" * 200))
            self.assertEqual(raised.exception.status_code, 422)

    def test_nontraining_loss_is_batch_invariant(self):
        rows = [dialogue("a", "12"), dialogue("other", "many tokens"), dialogue("third", "x")]
        batch = train.chat_batch(self.vocab, rows, 192)
        self.net.train()
        first = train.validation_loss(self.net, batch, torch.device("cpu"), 1)
        self.assertTrue(self.net.training)
        second = train.validation_loss(self.net, batch, torch.device("cpu"), 2)
        self.assertAlmostEqual(first, second, places=5)

    def test_validation_cannot_be_output(self):
        data = self.root / "data"
        data.write_bytes(serialize([dialogue("other", "ok")]))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train.main(["--checkpoint", str(data), "--validation-corpus", str(data), "--overwrite"])
        self.assertEqual(data.read_bytes(), serialize([dialogue("other", "ok")]))

    @patch("torch.cuda.is_available", return_value=False)
    def test_replay_only_uses_matching_training_stream(self, _cuda):
        source = self.root / "data"
        source.write_bytes(serialize([dialogue("use 12", "12")]))
        result = self.root / "trained.pt"
        args = ["--warm-start", str(self.source), "--checkpoint", str(result), "--corpus", str(source),
                "--format", "jsonl", "--steps", "1", "--replay-data", str(self.root / "streams")]
        streams = {"train": torch.arange(160, dtype=torch.int16)}
        wrong = ByteBPETokenizer.train("Other data " * 5, 300, version=3)
        with patch("medha_local_llm.pretrain_1b.load_dataset", return_value=(wrong, streams, "id")):
            with self.assertRaisesRegex(ValueError, "tokenizers differ"):
                train.main(args)
        self.assertFalse(result.exists())
        with patch("medha_local_llm.pretrain_1b.load_dataset", return_value=(self.vocab, streams, "id")):
            with redirect_stdout(io.StringIO()):
                train.main(args)
        meta = torch.load(result, weights_only=True, map_location="cpu")["training"]
        self.assertEqual(meta["replay_fingerprint"], "id")
        self.assertEqual(meta["replay_weight"], 0.5)

    def test_language_scorer_only_counts_test_rows(self):
        items = []
        for split in ("train", "validation", "test"):
            key = next(str(i) for i in range(1000) if mix.partition(str(i)) == split)
            items.append((key, key, "Sample " + split, split, {"underlying_license": "fixture"}))
        mix.build(self.root / "mix", [iter(items)])
        report = eval_nivo_languages.evaluate(self.source, self.root / "mix/mix.jsonl")
        self.assertEqual(list(report["groups"]), ["test"])
        self.assertEqual(report["groups"]["test"]["examples"], 1)

    @patch("torch.cuda.is_available", return_value=False)
    def test_warm_start_preserves_parent_and_replays_scores(self, _cuda):
        output = self.root / "child"
        data = [dialogue("Use 12", "12"), dialogue("Use 23", "23")]
        with patch.object(numbers, "training_rows", return_value=data), redirect_stdout(io.StringIO()):
            run = numbers.continue_pilot(self.source, output, 1, 0.0008)
        self.assertEqual(run["training"]["warm_start_sha256"], numbers.nivo_transfer.digest(self.source))
        self.assertEqual([e["step"] for e in run["training"]["validation"]], [0, 1])
        child = output / "nivo-numbers.pt"
        model, restored = load_checkpoint(child, "cpu")
        self.assertEqual(restored.state(), self.vocab.state())
        self.assertFalse(torch.equal(model.token_embedding.weight, self.net.token_embedding.weight))
        with self.assertRaises(FileExistsError):
            numbers.continue_pilot(self.source, output, 1, 0.0008)
        with patch.object(numbers, "probes", return_value={"small": {"copy": data}}):
            group = numbers.evaluate(child)["sets"]["small"]["groups"]["copy"]
        self.assertEqual(group["total"], 2)
        self.assertEqual(group["exact"], group["generated_exact"])
