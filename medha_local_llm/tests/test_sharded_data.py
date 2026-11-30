"""Corpus and collective tests use local files and in-process rank fixtures."""
import concurrent.futures
import hashlib
import json
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

try:
    from medha_local_llm import sharded_data
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm import sharded_data

from medha_local_llm.tokenizer import ByteBPETokenizer


def corpus(root: Path, tokens: list[int] | None = None) -> Path:
    root.mkdir()
    tokenizer = ByteBPETokenizer()
    raw = json.dumps(tokenizer.state()).encode()
    (root / "tokenizer.json").write_bytes(raw)
    manifest = {
        "format": "medha-token-stream-i16le-v1", "tokenizer_sha256": hashlib.sha256(raw).hexdigest(),
        "vocab_size": tokenizer.vocab_size, "splits": {},
    }
    for split, ids in (("train", tokens or list(range(32))), ("validation", list(range(12)))):
        binary = struct.pack(f"<{len(ids)}h", *ids)
        (root / f"{split}.bin").write_bytes(binary)
        manifest["splits"][split] = {"tokens": len(ids), "sha256": hashlib.sha256(binary).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


class TwoRanks:
    """Exercise both callers' collective order, including one failing early."""
    def __init__(self) -> None:
        self.here = threading.local()
        self.barrier = threading.Barrier(2, timeout=8)
        self.packets = [None, None]

    def is_initialized(self):
        return True

    def get_rank(self):
        return self.here.rank

    def get_world_size(self):
        return 2

    def get_backend(self):
        return "gloo"

    def all_gather(self, output, local):
        self.packets[self.get_rank()] = local
        self.barrier.wait()
        for dest, source in zip(output, self.packets):
            dest.copy_(source)

    def run(self, paths):
        def worker(rank):
            self.here.rank = rank
            try:
                return sharded_data.load_sharded_dataset(paths[rank], 4, expected_vocab_size=262)[2]
            except ValueError as exc:
                return str(exc)
        with patch.object(sharded_data, "dist", self), concurrent.futures.ThreadPoolExecutor(2) as pool:
            return list(pool.map(worker, range(2)))


class ShardedDatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = corpus(self.root / "data")

    def test_full_hash_and_id_validation_only_once(self):
        with patch.object(sharded_data, "load_dataset", wraps=sharded_data.load_dataset) as full:
            fingerprints = TwoRanks().run([self.source, self.source])
        self.assertEqual(full.call_count, 1)
        expected = hashlib.sha256((self.source / "manifest.json").read_bytes()).hexdigest()
        self.assertEqual(fingerprints, [expected, expected])

    def test_all_ranks_fail_when_worker_cannot_open_its_mount(self):
        for value in TwoRanks().run([self.source, self.root / "missing"]):
            self.assertIn("failed on ranks [1]", value)

    def test_all_ranks_fail_when_lead_rank_detects_corrupt_bytes(self):
        token_file = self.source / "train.bin"
        token_file.write_bytes(b"xx" + token_file.read_bytes()[2:])
        for value in TwoRanks().run([self.source, self.source]):
            self.assertIn("failed on ranks [0]", value)

    def test_all_ranks_reject_valid_but_different_manifests(self):
        other = corpus(self.root / "different", tokens=list(range(32, 64)))
        for value in TwoRanks().run([self.source, other]):
            self.assertIn("disagree on corpus manifest fingerprint", value)

    def test_reject_out_of_range_signed_or_positive_token_with_matching_digest(self):
        for bad_id in (-1, 262):
            source = corpus(self.root / str(bad_id), tokens=[1, 2, 3, 4, bad_id])
            with self.subTest(bad_id=bad_id), self.assertRaisesRegex(ValueError, "outside the vocabulary"):
                sharded_data.load_sharded_dataset(source, 4, expected_vocab_size=262)

    def test_reject_model_vocabulary_mismatch(self):
        with self.assertRaisesRegex(ValueError, "differs from the model preset"):
            sharded_data.load_sharded_dataset(self.source, 4)

    def test_training_is_rank_and_microbatch_specific_and_replays_after_restart(self):
        data = torch.arange(1000, dtype=torch.int16)
        args = dict(split="train", sequence=4, size=8, seed=7, step=1, rank=0, microbatch=0, device=torch.device("cpu"))
        x, y = sharded_data.sample_batch(data, **args)
        torch.testing.assert_close(y, x + 1)
        torch.manual_seed(984)
        torch.testing.assert_close(sharded_data.sample_batch(data, **args)[0], x)
        for key in ("step", "rank", "microbatch", "seed"):
            different = sharded_data.sample_batch(data, **{**args, key: args[key] + 1})[0]
            self.assertFalse(torch.equal(x, different), key)
        args["split"] = "validation"
        valid = sharded_data.sample_batch(data, **args)[0]
        torch.testing.assert_close(sharded_data.sample_batch(data, **{**args, "step": 99})[0], valid)
        self.assertFalse(torch.equal(valid, x))
        self.assertFalse(torch.equal(valid, sharded_data.sample_batch(data, **{**args, "rank": 1})[0]))
