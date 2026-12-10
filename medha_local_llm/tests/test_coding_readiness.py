import unittest
from types import SimpleNamespace

from medha_local_llm.coding_readiness import (
    ToolExercise,
    complete,
    exercises,
    is_counterexample,
    repo_patch,
    tool_case,
)
from medha_local_llm.tokenizer import ByteBPETokenizer


class CodingReadinessTests(unittest.TestCase):
    def test_test_generation_requires_a_real_counterexample(self):
        self.assertTrue(is_counterexample("-3", abs, lambda x: x))
        self.assertFalse(is_counterexample("3", abs, lambda x: x))
        self.assertFalse(is_counterexample("float('nan')", abs, lambda x: x))

    def test_repository_patch_requires_the_expected_file_and_a_correct_function(self):
        exercise = next(case for case in exercises() if case.id == "repo-fee")
        self.assertTrue(exercise.check("fee.py|def solve(x): return x + 4"))
        self.assertFalse(exercise.check("main.py|def solve(x): return x + 4"))
        self.assertFalse(exercise.check("fee.py|def solve(x): return x - 4"))
        self.assertFalse(repo_patch("fee.py", "fee.py", lambda _: True))

    def test_tool_rejects_unlisted_reads_and_uses_actual_fixture_observation(self):
        fixture = ToolExercise("tool", "stock.txt", {"stock.txt": "13", "old.txt": "9"})
        rejected = tool_case(fixture, lambda _: ("READ old.txt", None))
        self.assertFalse(rejected["passed"])
        self.assertEqual(rejected["tool_calls"], [])
        answers = iter([("READ stock.txt", None), ("13", None)])
        observed_prompts = []

        def answer(prompt: str) -> tuple[str, None]:
            observed_prompts.append(prompt)
            return next(answers)

        accepted = tool_case(fixture, answer)
        self.assertTrue(accepted["passed"])
        self.assertEqual(accepted["tool_calls"][0]["observation"], "13")
        self.assertIn("observed 13", observed_prompts[1])

    def test_context_limit_is_explicit_and_cannot_score_as_a_wrong_answer(self):
        model = SimpleNamespace(config=SimpleNamespace(block_size=4))
        self.assertEqual(complete(model, ByteBPETokenizer(), "Long prompt"), ("", "context_exceeded"))
