"""Exercise filesystem errors and collective sequencing with two in-process ranks."""
from __future__ import annotations

import concurrent.futures
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

try:
    from medha_local_llm import sharded_storage as storage
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm import sharded_storage as storage


class FixtureGroup:
    ReduceOp = storage.dist.ReduceOp

    def __init__(self) -> None:
        self.local = threading.local()
        self.barrier = threading.Barrier(2, timeout=10)
        self.flags = [0, 0]

    def is_initialized(self):
        return True

    def get_world_size(self):
        return 2

    def get_rank(self):
        return self.local.rank

    def broadcast(self, tensor, src):
        if self.get_rank() == src:
            self.header = tensor.clone()
        self.barrier.wait()
        tensor.copy_(self.header)
        self.barrier.wait()

    def all_reduce(self, tensor, op):
        assert op == self.ReduceOp.MAX
        self.flags[self.get_rank()] = tensor.item()
        self.barrier.wait()
        tensor.fill_(max(self.flags))
        self.barrier.wait()

    def run(self, paths):
        def worker(rank):
            self.local.rank = rank
            try:
                storage.verify_shared_directory(paths[rank], torch.device("cpu"))
            except ValueError as exc:
                return str(exc)
            return ""

        with patch.object(storage, "dist", self), concurrent.futures.ThreadPoolExecutor(2) as pool:
            return list(pool.map(worker, range(2)))


class SharedDirectoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_both_ranks_confirm_shared_volume_and_remove_only_probe_files(self):
        keep = self.root / "existing-checkpoint"
        keep.write_text("keep")
        self.assertEqual(FixtureGroup().run([self.root, self.root]), ["", ""])
        self.assertEqual(list(self.root.iterdir()), [keep])
        self.assertEqual(keep.read_text(), "keep")

    def test_worker_on_a_different_volume_fails_on_all_ranks(self):
        separate = self.root / "other-volume"
        separate.mkdir()
        a, b = FixtureGroup().run([self.root, separate])
        self.assertEqual(a, b)
        self.assertIn("at least one rank could not read", a)
        self.assertEqual(list(self.root.iterdir()), [separate])

    def test_root_setup_failure_preserves_the_existing_file(self):
        file = self.root / "occupied"
        file.write_text("keep")
        a, b = FixtureGroup().run([file, file])
        self.assertEqual(a, b)
        self.assertIn("could not create", a)
        self.assertEqual(file.read_text(), "keep")

    def test_worker_cannot_overwrite_or_delete_an_unowned_marker(self):
        original = storage._publish
        def inject_collision(path, payload, owned):
            if path.name == "rank-1":
                path.write_bytes(b"belongs to another writer")
            original(path, payload, owned)

        with patch.object(storage, "_publish", side_effect=inject_collision):
            a, b = FixtureGroup().run([self.root, self.root])
        self.assertEqual(a, b)
        self.assertIn("write its own", a)
        self.assertIn("remove its probe directory", a)
        probe, = self.root.iterdir()
        leftover, = probe.iterdir()
        self.assertEqual(leftover.read_bytes(), b"belongs to another writer")

    def test_coordinator_must_see_every_rank_marker_before_cleanup(self):
        original = storage._matches
        with patch.object(storage, "_matches", side_effect=lambda p, v: p.name != "rank-1" and original(p, v)):
            a, b = FixtureGroup().run([self.root, self.root])
        self.assertEqual(a, b)
        self.assertIn("verify all rank markers", a)
        self.assertEqual(list(self.root.iterdir()), [])
