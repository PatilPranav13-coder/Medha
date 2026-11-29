import unittest

try:
    from medha_local_llm.research_1b import describe
except ModuleNotFoundError:
    from research_1b import describe


class ResearchArchitectureTests(unittest.TestCase):
    def test_actual_torch_parameter_count_and_shape(self):
        report = describe()
        self.assertEqual(report["parameter_count"], 1_006_751_232)
        self.assertEqual(report["status"], "architecture_only_no_trained_weights")
        self.assertEqual(report["config"]["block_size"], 4096)
        self.assertEqual(report["config"]["n_kv_heads"], 4)
        self.assertTrue(report["config"]["tie_embeddings"])
