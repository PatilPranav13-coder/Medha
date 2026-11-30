"""Control-plane and graph checks that do not require a GPU allocation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from medha_local_llm import pretrain_1t as driver
from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.pretrain_1t import EXPECTED_PARAMETERS, check_capacity, check_options, parser, verify_graph
from medha_local_llm.research_1t import trillion_config


class FullTrainingTests(unittest.TestCase):
    def test_full_context_backward_reaches_the_entire_trillion_parameter_design(self):
        config = trillion_config()
        report = verify_graph(config, config.block_size)
        self.assertEqual(report["unique_parameters_in_gradient_shapes"], EXPECTED_PARAMETERS)
        self.assertEqual(report["unique_tensors_with_gradient"], 1154)
        self.assertEqual(report["numeric_optimizer_steps"], 0)

    def test_metadata_backward_accounts_for_tied_and_trainable_parameters(self):
        config = ModelConfig(vocab_size=384, block_size=8, n_embed=32, n_layers=2, n_heads=4, n_kv_heads=2)
        report = verify_graph(config, 8)
        expected = sum(p.numel() for p in MedhaTransformer(config).parameters())
        self.assertEqual(report["unique_parameters_in_gradient_shapes"], expected)
        self.assertEqual(report["numeric_optimizer_steps"], 0)
        with self.assertRaisesRegex(ValueError, "context"):
            verify_graph(config, 9)

    def test_disconnected_weight_invalidates_graph_verification(self):
        class Disconnected(MedhaTransformer):
            def __init__(self, config):
                super().__init__(config)
                self.unused = torch.nn.Parameter(torch.empty(1))

        config = ModelConfig(vocab_size=384, block_size=8, n_embed=32, n_layers=1, n_heads=4, n_kv_heads=2)
        with patch("medha_local_llm.pretrain_1t.MedhaTransformer", Disconnected):
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                verify_graph(config, 8)

    def test_infeasible_allocations_fail_before_materialization(self):
        storage = 12 * EXPECTED_PARAMETERS
        with self.assertRaisesRegex(ValueError, "multi-GPU"):
            check_capacity(1, 2**60, storage)
        with self.assertRaisesRegex(ValueError, "GPU memory"):
            check_capacity(512, 16 * EXPECTED_PARAMETERS // 512, storage)
        with self.assertRaisesRegex(ValueError, "storage"):
            check_capacity(512, 2**60, storage - 1)
        check_capacity(512, 2**60, storage)

    def test_absolute_step_targets_and_schedule(self):
        args = parser().parse_args(["train", "--data", "corpus", "--checkpoint-dir", "output",
                                    "--steps", "1", "--schedule-steps", "2"])
        check_options(args)
        args.steps = 3
        with self.assertRaises(ValueError):
            check_options(args)
        args.steps = 1
        args.lr = float("nan")
        with self.assertRaises(ValueError):
            check_options(args)


class CheckpointPlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.args = SimpleNamespace(checkpoint_dir=self.directory, resume=None, steps=9, save_every=4)

    def leader(self) -> int:
        with patch.object(driver.dist, "get_rank", return_value=0), patch.object(driver.dist, "broadcast"):
            return driver.check_checkpoint_plan(self.args, torch.device("cpu"))

    def test_fresh_and_resumed_plans_allow_unrelated_checkpoints(self):
        for name in ("step-00000002", "step-00000010", "step-000000008", ".step-00000004.pending"):
            (self.directory / name).mkdir()
        self.assertEqual(self.leader(), 0)
        # An operator may rename a completed checkpoint. The manifest controls the cursor.
        self.args.resume = self.directory / "reviewed-run"
        self.args.resume.mkdir()
        (self.args.resume / "complete.json").write_text(json.dumps({"step": 5}), encoding="utf-8")
        (self.directory / "step-00000004").mkdir()
        (self.directory / "step-00000005").mkdir()
        self.assertEqual(self.leader(), 5)

    def test_intermediate_and_final_collisions_fail_on_every_rank(self):
        for step in (4, 8, 9):
            with self.subTest(step=step):
                entry = self.directory / f"step-{step:08d}"
                entry.touch()
                broadcasts: list[torch.Tensor] = []

                def record(value: torch.Tensor, src: int) -> None:
                    broadcasts.append(value.clone())

                with patch.object(driver.dist, "get_rank", return_value=0), patch.object(driver.dist, "broadcast", record):
                    with self.assertRaisesRegex(ValueError, entry.name) as leader_error:
                        driver.check_checkpoint_plan(self.args, torch.device("cpu"))

                def receive(value: torch.Tensor, src: int) -> None:
                    value.copy_(broadcasts.pop(0))

                with patch.object(driver.dist, "get_rank", return_value=1), patch.object(driver.dist, "broadcast", receive):
                    with self.assertRaises(ValueError) as worker_error:
                        driver.check_checkpoint_plan(self.args, torch.device("cpu"))
                self.assertEqual(str(worker_error.exception), str(leader_error.exception))
                self.assertFalse(broadcasts)
                entry.unlink()

    def test_invalid_resume_and_nonadvancing_target_fail_early(self):
        self.args.resume = self.directory
        with self.assertRaisesRegex(ValueError, "complete.json"):
            self.leader()
        for step in (-1, True, 1 << 63, 9):
            with self.subTest(step=step):
                (self.directory / "complete.json").write_text(json.dumps({"step": step}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.leader()
