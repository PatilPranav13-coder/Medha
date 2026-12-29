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
from scripts import audit_nivo_instructions as audit, eval_nivo_languages, prepare_nivo_mix as mix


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

    def test_shared_workspace_prefix_does_not_make_different_questions_duplicates(self) -> None:
        system = {"role": "system", "content": "Workspace instructions"}
        one = [system, *dialogue("First question", "A")]
        two = [system, *dialogue("Second question", "B")]
        train.check_splits([one], [two])
        train.check_splits([two], [one])

    def test_dated_system_text_cannot_hide_a_reused_question(self) -> None:
        question = dialogue("café now", "original")
        training = [{"role": "system", "content": "Monday"}, *question]
        for prefix in ([], [{"role": "system", "content": "Tuesday"}]):
            changed = [*prefix, *dialogue("cafe\u0301  now", "a different answer")]
            with self.assertRaisesRegex(ValueError, "share"):
                train.check_splits([training], [changed])
            with self.assertRaisesRegex(ValueError, "share"):
                train.check_splits([changed], [training])
            with self.assertRaisesRegex(ValueError, "Repeated"):
                train.check_splits([dialogue("Other", "OK")], [training, changed])

    def test_tool_call_contexts_follow_supervised_roles(self) -> None:
        trace = [
            {"role": "system", "content": "Tool use"},
            {"role": "user", "content": "Find the value"},
            {"role": "tool_call", "content": "read"},
            {"role": "tool_result", "content": "7"},
            {"role": "assistant", "content": "Seven"},
        ]
        # The call is a training target even when its result and answer change.
        changed = [trace[1], {**trace[2], "content": "search"}, trace[3], trace[4]]
        with self.assertRaisesRegex(ValueError, "share"):
            train.check_splits([trace], [changed])
        alternate = [*trace[:3], {**trace[3], "role": "tool"}, trace[4]]
        self.assertEqual(train.prompt_key(trace), train.prompt_key(alternate))
        self.assertEqual(train.distinct_chats([trace, alternate]), [trace])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            train.check_splits([dialogue("Other", "OK")], [trace, alternate])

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

    def test_checkpoint_change_during_scoring_load_cannot_relabel_weights(self) -> None:
        original = MedhaTransformer.load_state_dict

        def mutate(model, state, **kwargs):
            result = original(model, state, **kwargs)
            with self.source.open("ab") as stream:
                stream.write(b"changed")
            return result

        with patch.object(MedhaTransformer, "load_state_dict", mutate):
            for evaluate in (numbers.evaluate, numbers.nivo_transfer.evaluate):
                with self.subTest(evaluate=evaluate.__module__), self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    with patch.object(numbers.nivo_transfer, "probe_sets", return_value={}), \
                         patch.object(numbers, "probes", return_value={}):
                        evaluate(self.source)

    def test_dialogue_audit_uses_same_loaded_decoder_after_checkpoint_rotation(self) -> None:
        before = numbers.nivo_transfer.digest(self.source)
        decoded = []
        probes = {"suite": {"copy": [dialogue("Challenge", "1")]}}
        history = {"new_dialogue": {"dialogue": [dialogue("History", "2")]},
                   "wording_audit": {"correction": [dialogue("Correction", "3")]}}
        original = numbers.nivo_pilot.score

        def rotate(model, vocab, groups):
            decoded.append(model)
            save_checkpoint(self.source, MedhaTransformer(self.net.config), vocab)
            return original(model, vocab, groups)

        def check_model(model, vocab, case):
            self.assertIs(model, decoded[0])
            return True, True

        with patch.object(audit, "challenge", return_value=probes), \
             patch.object(audit.data, "datasets", return_value=([], [])), \
             patch.object(audit.data, "test_sets", return_value=history), \
             patch.object(numbers.nivo_pilot, "score", side_effect=rotate), \
             patch.object(audit, "play", side_effect=check_model) as play:
            report = audit.audit(self.source)
        self.assertEqual(play.call_count, 2)
        self.assertNotEqual(numbers.nivo_transfer.digest(self.source), before)
        self.assertEqual(report["checkpoint_sha256"], before)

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
        corpus = self.root / "mix/mix.jsonl"
        report = eval_nivo_languages.evaluate(self.source, corpus)
        self.assertEqual(report["checkpoint_sha256"], numbers.nivo_transfer.digest(self.source))
        self.assertEqual(report["source_sha256"], numbers.nivo_transfer.digest(corpus))

        records = eval_nivo_languages.records

        def replace_after_read(path):
            yield from records(path)
            path.write_text("changed", encoding="utf-8")

        with patch.object(eval_nivo_languages, "records", replace_after_read):
            with self.assertRaisesRegex(ValueError, "corpus changed"):
                eval_nivo_languages.evaluate(self.source, corpus)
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
