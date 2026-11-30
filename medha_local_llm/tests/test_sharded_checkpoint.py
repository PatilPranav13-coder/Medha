"""Offline tests of the DCP storage contract using a tiny native PyTorch module."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

try:
    from medha_local_llm import sharded_checkpoint as checkpoints
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm import sharded_checkpoint as checkpoints


class ShardedCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "step-1"
        self.settings = {"corpus_sha256": "fixture", "seed": 10, "micro_batch": 1}
        self.model = torch.nn.Linear(3, 2)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.007)
        self.advance(self.model, self.optimizer)

    @staticmethod
    def advance(model: torch.nn.Module, optimizer: torch.optim.AdamW) -> None:
        optimizer.zero_grad(set_to_none=True)
        model(torch.tensor([[1.0, 4.0, 2.0]])).square().mean().backward()
        optimizer.step()

    def save(self) -> None:
        checkpoints.save_checkpoint(self.directory, self.model, self.optimizer, step=1, settings=self.settings)

    def test_resume_preserves_next_adamw_update(self) -> None:
        self.save()
        restored = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(restored.parameters(), lr=0.02)
        self.assertEqual(checkpoints.load_checkpoint(self.directory, restored, optimizer, settings=self.settings), 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.007)
        self.advance(self.model, self.optimizer)
        self.advance(restored, optimizer)
        for expected, actual in zip(self.model.parameters(), restored.parameters(), strict=True):
            self.assertTrue(torch.equal(expected, actual))
            for field in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(self.optimizer.state[expected][field], optimizer.state[actual][field]))

    def test_failed_write_remains_unpublished_and_can_retry(self) -> None:
        with patch.object(checkpoints.dcp, "save", side_effect=OSError("interrupted write")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.save()
        self.assertFalse(self.directory.exists())
        with self.assertRaises(ValueError):
            checkpoints.load_checkpoint(self.directory, self.model, self.optimizer, settings=self.settings)
        self.save()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.save()

    def test_mismatch_and_damage_fail_before_dcp_load(self) -> None:
        self.save()
        with patch.object(checkpoints.dcp, "load", side_effect=AssertionError("DCP was reached")):
            with self.assertRaisesRegex(ValueError, "settings differ"):
                checkpoints.load_checkpoint(self.directory, self.model, self.optimizer, settings={"seed": 11})
            for name in ("__0_0.distcp", ".metadata"):
                with self.subTest(name=name):
                    file = self.directory / "rank-000000" / name
                    original = file.read_bytes()
                    damaged = bytes([original[0] ^ 1]) + original[1:]
                    file.write_bytes(damaged)
                    with self.assertRaisesRegex(ValueError, "digest differs"):
                        checkpoints.load_checkpoint(self.directory, self.model, self.optimizer, settings=self.settings)
                    file.write_bytes(original)

    def test_rejects_incompatible_world_version_or_progress(self) -> None:
        self.save()
        marker = self.directory / "complete.json"
        original = json.loads(marker.read_bytes())
        for key, replacement in (("world_size", 4), ("torch", "other"), ("format", "other"), ("step", 2)):
            with self.subTest(key=key):
                marker.write_text(json.dumps(dict(original, **{key: replacement})), encoding="utf-8")
                with self.assertRaises(ValueError):
                    checkpoints.load_checkpoint(self.directory, self.model, self.optimizer, settings=self.settings)
