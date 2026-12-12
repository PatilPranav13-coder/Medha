import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from medha_local_llm.model import MedhaTransformer, load_checkpoint
from medha_local_llm.train_web_requirements import corpus
from medha_local_llm.web_evaluation import TRANSFER
from medha_local_llm.web_requirements import FORMAT, MAX_BYTES, TAGS, WebRequirements, pilot_config, words


class WebRequirementsTests(unittest.TestCase):
    def test_positive_pair_and_prompt_separation(self):
        rows, panel = corpus()
        training = {tuple(parts) for parts, _ in rows}
        self.assertEqual(len(training), len(rows))
        self.assertFalse(training & {tuple(words(text)) for text, _ in panel + TRANSFER})
        sets = [{TAGS[i] for i in labels if i} for _, labels in rows]
        reserved = {frozenset(pair) for _, pair in panel}
        self.assertEqual(len(reserved), 9)
        self.assertFalse(any(pair <= actual for actual in sets for pair in reserved))
        self.assertEqual(set.union(*sets), set(TAGS[1:]))
        self.assertTrue(all(len(parts) == len(labels) <= pilot_config().block_size for parts, labels in rows))

    def test_integrity_and_size_checked_before_loading(self):
        with TemporaryDirectory() as tmp, patch.object(torch, "load") as load:
            path = Path(tmp) / "model.pt"
            for data, digest in [(b"changed", "0" * 64), (b"x" * (MAX_BYTES + 1), None)]:
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "integrity"):
                    WebRequirements.load(path, digest or hashlib.sha256(data).hexdigest())
            load.assert_not_called()

    def test_bad_format_and_lexicon_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for checkpoint in (
                {"format": "unknown"},
                {"format": FORMAT, "tags": ()},
                {"format": FORMAT, "tags": TAGS, "lexicon": ["a", "a"]},
            ):
                torch.save(checkpoint, path)
                with self.assertRaises(ValueError):
                    WebRequirements.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
                with self.assertRaises(ValueError):
                    load_checkpoint(path, "cpu")

    def test_limit_and_unknown_word_abstention(self):
        model = WebRequirements(MedhaTransformer(pilot_config()), [], "test")
        with patch("medha_local_llm.web_requirements.scores") as score:
            for text, budget in [("", 1), ("two words", 1), ("a " * 97, 100), ("a" * 2049, 100)]:
                with self.assertRaises(ValueError):
                    model.predict(text, budget)
            score.assert_not_called()
            score.return_value = torch.tensor([[[0.0] + [100.0] + [0.0] * (len(TAGS) - 2)]])
            self.assertEqual(model.predict("unseen", 1), ([], 1))
            score.return_value = torch.tensor([[[float("nan")]]])
            with self.assertRaises(ValueError):
                model.predict("unseen", 1)
