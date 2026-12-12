import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

try:
    from medha_local_llm import research_1t as preset
    from medha_local_llm.research_1t import audit_layers, describe, topology, trillion_config, verify_size
except ModuleNotFoundError:
    import research_1t as preset
    from research_1t import audit_layers, describe, topology, trillion_config, verify_size


class TrillionArchitectureTests(unittest.TestCase):
    def test_weight_scan_reads_values_and_rejects_other_architectures(self):
        from dataclasses import asdict
        config = preset.ModelConfig(vocab_size=270, n_embed=16, n_layers=2, n_heads=2, n_kv_heads=1)
        model = preset.MedhaTransformer(config)
        state = model.state_dict()
        state["norm.weight"][0] = float("nan")
        state["norm.weight"][1] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pt"
            torch.save({"checkpoint_version": preset.CHECKPOINT_VERSION, "config": asdict(config), "model": state}, path)
            with self.assertRaisesRegex(ValueError, "exact dense 1T"):
                preset.audit_checkpoint(path)
            with patch.object(preset, "trillion_config", return_value=config):
                report = preset.audit_checkpoint(path)
            self.assertEqual(report["nonfinite"], 1)
            self.assertEqual(report["weights"]["norm.weight"]["zeros"], 1)
            self.assertEqual(report["unique_parameters"], sum(p.numel() for p in model.parameters()))

    def test_all_blocks_and_full_context_prefill(self):
        report = audit_layers()
        self.assertEqual([x["block"] for x in report["layers"]], list(range(128)))
        self.assertTrue(all(len(x["weights"]) == 9 for x in report["layers"]))
        self.assertEqual(report["unique_parameters"], 1_001_103_584_256)
        self.assertEqual(report["bf16_full_prefill_logits_bytes"], 268_435_456)
        self.assertEqual(report["bf16_generation_prefill_logits_bytes"], 65_536)

    def test_native_dense_preset_counts_actual_unique_tensors(self):
        report = describe()
        self.assertEqual(report["config"]["n_layers"], 128)
        self.assertEqual(trillion_config().head_dim, 128)
        self.assertEqual(report["parameter_count"], 1_001_103_584_256)
        self.assertEqual(report["bf16_weights_only_bytes"], 2_002_207_168_512)

    def test_pipeline_does_not_change_logical_count_and_accounts_for_weight_copy(self):
        size = verify_size()
        single = topology(size, tp=1, pp=1, shard=1)
        partitioned = topology(size, tp=8, pp=16, shard=8, gpu_gib=80)
        self.assertEqual(single["aggregate_pipeline_parameter_copies"], size.unique_parameters)
        self.assertEqual(partitioned["aggregate_pipeline_parameter_copies"], size.unique_parameters + size.embedding)
        self.assertEqual(partitioned["max_stage_parameter_copies"],
                         8 * size.block + size.embedding + size.final_norm)
        self.assertEqual(partitioned["world_size"], 1024)
        self.assertEqual(partitioned["capacity_status"], "peak_memory_not_validated")

    def test_invalid_partition_and_definite_memory_failure(self):
        size = verify_size()
        with self.assertRaisesRegex(ValueError, "key/value heads"):
            topology(size, tp=9, pp=16, shard=2)
        with self.assertRaisesRegex(ValueError, "layers"):
            topology(size, tp=8, pp=7, shard=2)
        with self.assertRaisesRegex(ValueError, "positive"):
            topology(size, tp=0, pp=16, shard=8)
        report = topology(size, tp=1, pp=1, shard=1, gpu_gib=80)
        self.assertEqual(report["capacity_status"], "rejected_by_ideal_state_floor")
