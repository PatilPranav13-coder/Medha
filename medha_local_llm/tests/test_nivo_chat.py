"""The Nivaru training format still accepts historical assistant turns."""
import unittest

from medha_local_llm.train import parse_conversations


class TrainingFormatTests(unittest.TestCase):
    def test_mixed_assistant_prefixes_preserve_text(self):
        rows = parse_conversations("User: First\nMedha: A: B\nUser: Next\nNivo: Δp: 5 Pa\nUser: Now\nNivaru: My name is Nivaru.")
        self.assertEqual([row[-1] for row in rows], [
            {"role": "assistant", "content": "A: B"},
            {"role": "assistant", "content": "Δp: 5 Pa"},
            {"role": "assistant", "content": "My name is Nivaru."},
        ])
