"""Use an offline, two-rank CPU fixture to check the cluster probe's recovery contract."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    from medha_local_llm import check_training_cluster as probe
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm import check_training_cluster as probe


def _worker(rank: int, root: str) -> None:
    if sys.platform.startswith("linux"):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    directory = Path(root)
    dist.init_process_group("gloo", store=dist.FileStore(str(directory / "rendezvous"), 2),
                            rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        probe.run_probe(directory / "private", torch.device("cpu"))
    finally:
        dist.destroy_process_group()


class TrainingClusterProbeTests(unittest.TestCase):
    def test_cli_rejects_cpu_before_creating_output(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "private"
            with patch.object(sys, "argv", ["check_training_cluster", "--output-dir", str(output)]), \
                    patch.object(torch.cuda, "is_available", return_value=False), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                probe.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(output.exists())

    @unittest.skipUnless(dist.is_gloo_available(), "Two-rank offline probe requires the Gloo backend.")
    def test_two_local_ranks_verify_recovery_and_preserve_existing_files(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "private"
            directory.mkdir()
            existing = directory / "medha-probe-existing"
            existing.mkdir()
            sentinel = existing / "result.json"
            sentinel.write_text("previous run")
            mp.spawn(_worker, args=(root,), nprocs=2, join=True)
            self.assertEqual(sentinel.read_text(), "previous run")
            runs = [path for path in directory.iterdir() if path != existing]
            self.assertEqual(len(runs), 1)
            report = json.loads((runs[0] / "result.json").read_bytes())
            self.assertEqual(report["fixture_parameters"], 8400)
            self.assertEqual(report["maximum_absolute_difference"], 0.0)
            self.assertEqual((report["restored_step"], report["compared_step"]), (1, 2))
            self.assertEqual((report["backend"], report["ranks"], report["compute_dtype"]), ("gloo", 2, "fp32"))
            self.assertTrue((Path(report["checkpoint"]) / "complete.json").is_file())
