import unittest

try:
    from medha_local_llm.research_1t import describe, topology, trillion_config, verify_size
except ModuleNotFoundError:
    from research_1t import describe, topology, trillion_config, verify_size


class TrillionArchitectureTests(unittest.TestCase):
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

    def test_trainer_replicas_can_exceed_the_ideal_floor(self):
        report = topology(verify_size(), tp=8, pp=16, shard=2, gpu_gib=62)
        self.assertLess(report["ideal_fp32_adamw_state_per_gpu_gib"], 62)
        self.assertGreater(report["trainer_fp32_adamw_state_floor_per_gpu_gib"], 62)
        self.assertEqual(report["capacity_status"], "rejected_by_trainer_state_floor")
