import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from medha_local_llm.model import ModelConfig
    from medha_local_llm.preflight_1b import preflight, static_training_state_floor, write_new_report
    from medha_local_llm.prepare_1b import prepare
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm.model import ModelConfig
    from medha_local_llm.preflight_1b import preflight, static_training_state_floor, write_new_report
    from medha_local_llm.prepare_1b import prepare


def row(record_id, split, text):
    return {
        "schema_version": "1.0.0",
        "record_id": record_id,
        "dataset_split": split,
        "text": text,
        "provenance": {
            "source_dataset": "synthetic-preflight-fixture",
            "underlying_license": "test fixture",
            "usage_status": "approved",
        },
    }


class PretrainingPreflightTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "approved.jsonl"
        self.data = self.root / "tokens"
        self.source.write_text(
            json.dumps(row("train-1", "train", "engineering science tokens " * 50)) + "\n"
            + json.dumps(row("valid-1", "validation", "mathematics validation tokens " * 50)) + "\n",
            encoding="utf-8",
        )
        prepare(self.source, self.data, vocab_size=270, sample_bytes=4096, tokenizer_version=1)
        self.config = ModelConfig(
            vocab_size=270, block_size=64, n_embed=32, n_heads=4,
            n_kv_heads=2, n_layers=2, dropout=0.0,
        )
        self.hardware = {
            "available": True,
            "name": "fixture GPU",
            "compute_capability": [9, 0],
            "free_memory_bytes": 64 * 1024**3,
            "total_memory_bytes": 80 * 1024**3,
            "bf16_supported": True,
        }

    def run_preflight(self, **kwargs):
        data = kwargs.pop("data", self.data)
        kwargs.setdefault("sequence", 32)
        with (
            patch("medha_local_llm.preflight_1b.research_config", return_value=self.config),
            patch("medha_local_llm.preflight_1b._cuda_info", return_value=self.hardware),
        ):
            return preflight(data, **kwargs)

    def test_static_memory_floor_is_explicit_and_exact(self):
        floor = static_training_state_floor(100)
        self.assertEqual(floor, {
            "parameters_fp32_bytes": 400,
            "gradients_fp32_bytes": 400,
            "adamw_moments_fp32_bytes": 800,
            "total_static_floor_bytes": 1600,
        })

    def test_rejects_invalid_parameter_count(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                static_training_state_floor(value)

    def test_reports_verified_corpus_and_review_required_not_ready(self):
        report = self.run_preflight(device_name="cuda")
        self.assertEqual(report["preflight_status"], "REVIEW_REQUIRED")
        self.assertTrue(report["static_preflight_passed"])
        self.assertFalse(report["training_started"])
        self.assertEqual(report["dataset"]["integrity"], "verified")
        self.assertEqual(report["dataset"]["vocab_size"], 270)
        self.assertEqual(report["hardware"]["name"], "fixture GPU")
        self.assertIn("does not authorize a long training job", report["acceptance_boundary"])

    def test_blocks_when_static_state_floor_exceeds_free_memory(self):
        self.hardware["free_memory_bytes"] = 1
        report = self.run_preflight(device_name="cuda")
        self.assertEqual(report["preflight_status"], "BLOCKED")
        self.assertFalse(report["static_preflight_passed"])
        self.assertTrue(any("static" in reason for reason in report["blockers"]))

    def test_blocks_when_cuda_is_unavailable(self):
        with (
            patch("medha_local_llm.preflight_1b.research_config", return_value=self.config),
            patch("medha_local_llm.preflight_1b._cuda_info", return_value={"available": False, "reason": "fixture has no CUDA"}),
        ):
            report = preflight(self.data, sequence=32, device_name="cuda")
        self.assertEqual(report["preflight_status"], "BLOCKED")
        self.assertIn("fixture has no CUDA", report["blockers"][0])

    def test_blocks_cpu_for_the_one_billion_preset(self):
        report = self.run_preflight(device_name="cpu")
        self.assertEqual(report["preflight_status"], "BLOCKED")
        self.assertTrue(any("requires a CUDA" in reason for reason in report["blockers"]))

    def test_blocks_requested_bf16_when_device_does_not_support_it(self):
        self.hardware["bf16_supported"] = False
        report = self.run_preflight(device_name="cuda", bf16=True)
        self.assertEqual(report["preflight_status"], "BLOCKED")
        self.assertTrue(any("BF16" in reason for reason in report["blockers"]))

    def test_rejects_token_stream_tampering_before_reporting(self):
        token_file = self.data / "train.bin"
        content = token_file.read_bytes()
        token_file.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        with (
            patch("medha_local_llm.preflight_1b.research_config", return_value=self.config),
            patch("medha_local_llm.preflight_1b._cuda_info", return_value=self.hardware),
            self.assertRaisesRegex(ValueError, "token digest"),
        ):
            preflight(self.data, sequence=32, device_name="cuda")

    def test_refuses_symlinked_corpus_root(self):
        link = self.root / "linked-tokens"
        try:
            link.symlink_to(self.data, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Directory symlinks are unavailable on this host.")
        with self.assertRaisesRegex(ValueError, "non-symlink"):
            self.run_preflight(device_name="cuda", data=link)

    def test_report_creation_never_overwrites(self):
        target = self.root / "preflight.json"
        payload = {"preflight_status": "REVIEW_REQUIRED"}
        write_new_report(target, payload)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
        with self.assertRaises(FileExistsError):
            write_new_report(target, {"preflight_status": "BLOCKED"})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)


if __name__ == "__main__":
    unittest.main()
