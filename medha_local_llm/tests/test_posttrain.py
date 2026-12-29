"""Native post-training regression tests. No network, downloaded models, or executable examples."""
from __future__ import annotations

import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.native_evidence import STAGES, VERSION, counterfactual, make_records, paired_check
from evals.native_evidence import test_once as grade_frozen_run
from medha_local_llm.copy_supervision import aligned_loss, lexical_ids, links
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.posttrain import (
    Responses,
    comparisons,
    dpo_loss,
    extract,
    file_hash,
    group_loss,
    main,
    optimize,
    pair_margin,
    sample_group,
)
from medha_local_llm.preferences import Evidence, Pair, content_digest, load_splits
from medha_local_llm.tokenizer import ByteBPETokenizer


class PreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_records()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.row = copy.deepcopy(self.data["sft"][0])

    def write(self, rows, name="train"):
        path = self.folder / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_partition_counts_and_independent_labels(self):
        groups = set()
        for stage, count in zip(("sft", "dpo", "grpo", "validation", "test"), (1100, 320, 320, 120, 120), strict=True):
            split = stage if stage in {"validation", "test"} else "train"
            pairs = load_splits({split: self.write(self.data[stage])})[split]
            self.assertEqual(len(pairs), count)
            current = {row.group for row in pairs}
            self.assertFalse(current & groups)
            groups.update(current)

    def test_evidence_changes_keep_the_task_but_reject_static_guesses(self):
        model, tok = small_policy()
        items = load_splits({"test": self.write(self.data["test"][:5])})["test"]
        for item in items:
            altered = counterfactual(item)
            self.assertEqual(altered.prompt[-1]["content"].splitlines()[-1],
                             item.prompt[-1]["content"].splitlines()[-1])
            self.assertFalse(altered.evidence.accepts(item.chosen))
            self.assertEqual(item.group, altered.group)
            self.assertEqual(altered.split, "test")
        answer = tok.encode('{"status":"conflict"}') + [tok.eos_token_id]

        def always_conflict(tokens, **options):
            return torch.cat([tokens, torch.tensor([answer])], dim=1)

        with patch.object(model, "generate", side_effect=always_conflict):
            grades = paired_check(model, tok, items)
        self.assertEqual((grades["original"], grades["both_passed"], grades["identical_text"]), (1, 0, 5))

    def test_holdout_requires_unchanged_candidates_and_all_partitions(self):
        inputs = {}
        for stage in STAGES:
            path = self.write(self.data[stage][:1], stage + ".jsonl")
            inputs[stage] = {"sha256": file_hash(path)}
        checkpoint = self.folder / "initial.pt"
        checkpoint.write_bytes(b"invalid")
        report = {"version": VERSION, "partitions": inputs, "stages": {"initial": {"sha256": "0" * 64}}}
        self.write([report], "metrics.json")
        with self.assertRaisesRegex(ValueError, "Candidate changed"):
            grade_frozen_run(self.folder)
        report["stages"]["initial"]["sha256"] = file_hash(checkpoint)
        report["tokenizer"] = "0" * 64
        self.write([report], "metrics.json")
        with patch("evals.native_evidence.load_checkpoint", return_value=small_policy()):
            with self.assertRaisesRegex(ValueError, "Tokenizer changed"):
                grade_frozen_run(self.folder)
        self.write([], "sft.jsonl")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            grade_frozen_run(self.folder)
        self.write([{}], "test-results.json")
        with self.assertRaises(FileExistsError):
            grade_frozen_run(self.folder)

    def test_hidden_or_ambiguous_observations_are_rejected(self):
        for prefix in ("[9] Extra 31 V\n", "Changed 1:\n"):
            row = copy.deepcopy(self.row)
            row["prompt_messages"][-1]["content"] = prefix + row["prompt_messages"][-1]["content"]
            row["provenance"]["content_sha256"] = content_digest(row)
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                load_splits({"train": self.write([row])})

    def test_no_held_out_or_unapproved_material(self):
        for field, value in [("usage_status", "hold"), ("usage_status", "conditional"),
                             ("source_split", "test"), ("source_record_id", "other"),
                             ("declared_license", "unknown"), ("underlying_license", ""),
                             ("duplicate_cluster_id", ""), ("content_sha256", "0" * 64)]:
            row = copy.deepcopy(self.row)
            row["provenance"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_splits({"train": self.write([row])})
        with self.assertRaises(ValueError):
            load_splits({"train": self.write(self.data["validation"][:1])})

    def test_untrusted_metadata_and_duplicate_json_fields_fail_closed(self):
        for change in ({"source_split": "validation"}, {"extra": "text"}, {"preference_reason": ""},
                       {"prompt_messages": [{"role": "assistant", "content": "PRIVATE"}]},
                       {"chosen": self.row["rejected"]}, {"rejected": self.row["chosen"]},
                       {"source_metadata": {"evidence": {"function": "PRIVATE"}}}):
            row = {**copy.deepcopy(self.row), **change}
            row["provenance"]["content_sha256"] = content_digest(row)
            with self.assertRaises(ValueError) as error:
                load_splits({"train": self.write([row])})
            self.assertNotIn("PRIVATE", str(error.exception))
        path = self.write([self.row])
        path.write_text('{"chosen":"PRIVATE",' + path.read_text(encoding="utf-8")[1:], encoding="utf-8")
        with self.assertRaises(ValueError):
            load_splits({"train": path})

    def test_duplicate_prompt_id_or_cluster_across_partitions(self):
        for key in ("id", "group", "prompt"):
            other = copy.deepcopy(self.data["validation"][0])
            if key == "id":
                other["record_id"] = other["provenance"]["source_record_id"] = self.row["record_id"]
            if key == "group":
                other["provenance"]["duplicate_cluster_id"] = self.row["provenance"]["duplicate_cluster_id"]
            if key == "prompt":
                other["prompt_messages"] = copy.deepcopy(self.row["prompt_messages"])
                other["prompt_messages"][0]["content"] += "  "
                del other["source_metadata"]
            other["provenance"]["content_sha256"] = content_digest(other)
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_splits({"train": self.write([self.row]), "validation": self.write([other], "validation")})

    def test_verifier_rejects_wrong_unit_source_arithmetic_and_json_tricks(self):
        change = Evidence("A", "V", (("A", 8), ("A", 3)), "change")
        correct = '{"unit":"V","sources":[1,2],"value":-5}'
        self.assertTrue(change.accepts(correct))
        for bad in [correct.replace("-5", "5"), correct.replace("V", "A"), correct.replace("1,2", "2,1"),
                    correct.replace("1,2", "true,2"), correct.replace("-5", "NaN"), correct.replace("1,2", "1"),
                    correct.replace("-5", "-5.0"), '{"unit":"A",' + correct[1:], correct + " extra", "x" * 2049]:
            self.assertFalse(change.accepts(bad))
        self.assertTrue(Evidence("A", "V", change.readings, "read").accepts('{"status":"conflict"}'))
        self.assertTrue(Evidence("B", "V", change.readings, "read").accepts('{"status":"missing"}'))

    def test_swapped_parent_is_rejected_before_validation(self):
        train = self.write([self.row])
        val = self.write(self.data["validation"][:1], "validation")
        model, tok = small_policy()
        base, out = self.folder / "base.pt", self.folder / "trial"
        save_checkpoint(base, model, tok)

        def swap(sources):
            splits = load_splits(sources)
            with torch.no_grad():
                model.token_embedding.weight.add_(1)
            save_checkpoint(base, model, tok)
            return splits

        args = ["posttrain", "--base", str(base), "--out", str(out), "--method", "sft", "--steps", "1",
                "--train", str(train), "--validation", str(val), "--lr", "0.001"]
        with patch.object(sys, "argv", args), patch("medha_local_llm.posttrain.load_splits", side_effect=swap), \
                patch("medha_local_llm.posttrain.evaluate", side_effect=AssertionError("wrong parent evaluated")), \
                self.assertRaisesRegex(SystemExit, "Parent checkpoint changed"):
            main()
        self.assertFalse(out.exists())

    def test_cli_holds_base_immutable_and_reports_validation(self):
        train = self.write([self.row])
        val = self.write(self.data["validation"][:1], "validation")
        model, tok = small_policy()
        base, out = self.folder / "base.pt", self.folder / "trial"
        save_checkpoint(base, model, tok)
        contents = base.read_bytes()
        args = ["posttrain", "--base", str(base), "--out", str(out), "--method", "dpo", "--steps", "1",
                "--train", str(train), "--validation", str(val), "--lr", "0.001", "--max-tokens", "8", "--batch", "1"]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
            main()
            with self.assertRaises(FileExistsError):
                main()
        self.assertEqual(base.read_bytes(), contents)
        results = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(results["training"]["updates"], 1)
        self.assertEqual(results["after"]["graded"], 1)
        receipt = torch.load(out / "candidate.pt", weights_only=True, map_location="cpu")["training"]
        self.assertEqual(receipt["inputs"], results["inputs"])
        self.assertEqual(receipt["inputs"]["base"], file_hash(base))
        self.assertEqual(receipt["method"], "dpo")
        self.assertEqual(receipt["tokenizer_version"], tok.version)
        updated, _ = load_checkpoint(out / "candidate.pt", "cpu")
        self.assertFalse(torch.equal(model.token_embedding.weight, updated.token_embedding.weight))


def small_policy():
    torch.manual_seed(42)
    tok = ByteBPETokenizer(version=2)
    config = ModelConfig(vocab_size=tok.vocab_size, block_size=512, n_embed=16, n_heads=4,
                         n_kv_heads=2, n_layers=1, dropout=0.0)
    return MedhaTransformer(config).eval(), tok


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.net, self.tok = small_policy()
        prompt = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "history"},
                  {"role": "user", "content": "<assistant> literal"}]
        self.pair = Pair(prompt, "yes", "no", "one", None)

    def test_preflight_never_trains_on_test_or_unsampled_oversized_pairs(self):
        from dataclasses import replace
        for bad in (replace(self.pair, split="test"), replace(self.pair, rejected="z" * 1024)):
            before = self.net.token_embedding.weight.detach().clone()
            with self.assertRaises(ValueError):
                optimize(self.net, self.tok, [self.pair] * 20 + [bad], "sft", steps=1, lr=0.1, batch=1, seed=3)
            self.assertTrue(torch.equal(before, self.net.token_embedding.weight))
        unreachable = replace(self.pair, evidence=Evidence("A", "V", (("A", 1), ("B", 2)), "read"))
        with self.assertRaises(ValueError):
            optimize(self.net, self.tok, [unreachable], "grpo", steps=1, lr=0.001, seed=5, limit=1)

    def test_dpo_masks_history_and_pads_but_counts_eos(self):
        batch = comparisons([self.pair], self.tok, self.net)
        for i, answer in enumerate(["yes", "no"]):
            self.assertEqual(batch.targets[i, batch.mask[i]].tolist(),
                             [*self.tok.encode(answer), self.tok.eos_token_id])
        logp = batch.logp(self.net)
        self.assertEqual(logp[~batch.mask].abs().sum().item(), 0)
        self.assertAlmostEqual(dpo_loss(logp, logp, 0.2).item(), math.log(2), places=6)
        margin = pair_margin(logp).item()
        optimize(self.net, self.tok, [self.pair], "dpo", steps=3, lr=0.001, batch=1, seed=42)
        self.assertGreater(pair_margin(batch.logp(self.net)).item(), margin)

    def test_alignment_uses_only_the_last_question_and_masked_lexical_answers(self):
        symbols = self.tok.special_token_ids
        user, assistant = symbols["<user>"], symbols["<assistant>"]
        a, b, punctuation = (self.tok.encode(s)[0] for s in ["A", "B", "!"])
        x = torch.tensor([[user, a, assistant, b, user, a, a, punctuation, assistant, a, b, punctuation]])
        y = torch.cat((x[:, 1:], torch.tensor([[self.tok.eos_token_id]])), dim=1)
        mask = torch.ones_like(x, dtype=torch.bool)
        lexical = lexical_ids(self.tok, x.device)
        result = links(x, y, mask, lexical, user, assistant)
        self.assertEqual(result.nonzero().tolist(), [[0, 8, 5], [0, 8, 6]])
        mask[0, 8] = False
        self.assertFalse(links(x, y, mask, lexical, user, assistant).any())

    def test_alignment_has_a_gradient_but_no_serving_parameters_or_hooks(self):
        ids = self.tok.encode_chat([{"role": "user", "content": "5 V"}], add_assistant_prompt=True)
        batch = Responses.pack([(ids, self.tok.encode("5 V") + [self.tok.eos_token_id])],
                               self.tok.pad_token_id, 512, torch.device("cpu"))
        keys = set(self.net.state_dict())
        args = self.net, batch.inputs, batch.targets, batch.mask, self.tok, lexical_ids(self.tok, batch.inputs.device)
        ordinary = aligned_loss(*args, 0.0)
        guided = aligned_loss(*args, 0.1)
        self.assertGreater(guided.item(), ordinary.item())
        (guided - ordinary).backward()
        self.assertGreater(self.net.blocks[-1].attention.q_proj.weight.grad.abs().sum().item(), 0)
        self.assertFalse(self.net.blocks[-1].attention_norm._forward_hooks)
        self.assertEqual(keys, set(self.net.state_dict()))
        with patch.object(self.net, "forward", side_effect=ValueError):
            with self.assertRaises(ValueError):
                aligned_loss(*args, 0.1)
        self.assertFalse(self.net.blocks[-1].attention_norm._forward_hooks)

    def test_alignment_is_bounded_and_disabled_on_preference_updates(self):
        with self.assertRaises(ValueError):
            optimize(self.net, self.tok, [self.pair], "dpo", steps=1, seed=1, lr=0.01, alignment=0.1)
        too_long = torch.ones((1, 513), dtype=torch.long)
        with self.assertRaises(ValueError):
            aligned_loss(self.net, too_long, too_long, too_long.bool(), self.tok, too_long.bool(), 0.1)

    def test_reference_is_detached_and_margin_is_a_sum(self):
        logits = torch.tensor([[-1.0, -2], [-4, -3]], requires_grad=True)
        reference = torch.tensor([[-2.0, -2], [-4, -2]], requires_grad=True)
        loss = dpo_loss(logits, reference, 0.5)
        self.assertAlmostEqual(loss.item(), math.log1p(math.exp(-1)), places=6)
        loss.backward()
        self.assertIsNone(reference.grad)
        self.assertLess(logits.grad[0, 0], 0)
        self.assertGreater(logits.grad[1, 0], 0)

    def test_group_clipping_normalization_and_reference_penalty(self):
        old = torch.full((2, 2), -2.0, requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        rewards = torch.tensor([1.0, 0.0])
        actor = old.detach().clone().requires_grad_(True)
        loss = group_loss(actor, old, old, rewards, mask, beta=0.1)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertTrue(torch.allclose(actor.grad, torch.tensor([[-0.5, 0], [0.25, 0.25]])))
        improved = actor.detach() + torch.tensor([[0.6, 0], [-0.8, -0.8]])
        clipped = group_loss(improved, old, old, rewards, mask, beta=0)
        self.assertAlmostEqual(clipped.item(), -0.2, places=6)
        self.assertGreater(group_loss(improved, old, old, rewards, mask, beta=0.1), clipped)

    def test_online_sampling_keeps_raw_actions_and_rejects_special_tokens(self):
        eos, pad = self.tok.eos_token_id, self.tok.pad_token_id
        reply = self.tok.encode('{"status":"missing"}') + [eos]
        row = Pair(self.pair.prompt, "a", "b", "group", Evidence("B", "V", (("A", 5), ("A", 3)), "read"))

        def sample(tokens, **options):
            self.assertEqual((options["top_k"], options["temperature"], options["top_p"]), (0, 1.0, 1.0))
            return torch.cat([tokens, torch.tensor([reply, [pad] + reply[1:], [eos] * len(reply)])], dim=1)

        with patch.object(self.net, "generate", side_effect=sample):
            batch, score = sample_group(self.net, self.tok, row, 3, 32)
            self.assertEqual(score.tolist(), [1.0, 0, 0])
            self.assertEqual(batch.mask.sum(-1).tolist(), [len(reply), len(reply), 1])
            result = optimize(self.net, self.tok, [row], "grpo", steps=1, lr=0.0001, batch=3, seed=7)
            self.assertEqual(result["updates"], 2)
        self.assertIsNone(extract(reply[:-1], self.tok))
        self.assertIsNone(extract([self.tok.special_token_ids["<user>"], eos], self.tok))

    def test_uniform_rollouts_never_move_policy_and_windows_are_bounded(self):
        row = Pair(self.pair.prompt, "a", "b", "group", Evidence("B", "V", (("A", 5), ("A", 3)), "read"))
        before = self.net.token_embedding.weight.detach().clone()
        def fail(tokens, **kwargs):
            return torch.cat([tokens, torch.full((tokens.shape[0], 1), self.tok.eos_token_id)], dim=1)

        with patch.object(self.net, "generate", side_effect=fail):
            stats = optimize(self.net, self.tok, [row], "grpo", steps=2, lr=0.001, seed=42)
        self.assertEqual(stats["updates"], 0)
        self.assertTrue(torch.equal(before, self.net.token_embedding.weight))
        with self.assertRaises(ValueError):
            sample_group(self.net, self.tok, row, 2, self.net.config.block_size)
        with self.assertRaises(ValueError):
            Responses.pack([([1, 2], [3, 4])], 0, 2, torch.device("cpu"))
        with self.assertRaises(ValueError):
            optimize(self.net, self.tok, [self.pair], "grpo", steps=1, lr=0.001, seed=3)
