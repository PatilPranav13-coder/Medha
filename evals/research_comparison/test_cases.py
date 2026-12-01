"""Independent checks of the public calibration and generated, private case banks."""
from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import tempfile
import unittest
from unittest.mock import patch

from evals.research_comparison.cases import private_cases, write_private


PUBLIC = Path(__file__).with_name("cases_public.jsonl")


def load_public() -> list[dict]:
    return [json.loads(line) for line in PUBLIC.read_text(encoding="utf-8").splitlines()]


class ResearchCaseTests(unittest.TestCase):
    def test_separate_families_and_judge_only_fields(self) -> None:
        public = load_public()
        private = private_cases(12199)
        self.assertEqual(len(public), 12)
        counts = Counter(row["family"] for row in private)
        self.assertEqual(len(counts), 12)
        self.assertEqual(set(counts.values()), {2})
        self.assertTrue(set(counts).isdisjoint(row["family"] for row in public))
        for bank in (public, private):
            self.assertEqual(len({row["category"] for row in bank}), 5)
            self.assertEqual(len({row["id"] for row in bank}), len(bank))
            self.assertEqual(len({repr(row["evidence"]) for row in bank}), len(bank))
            for row in bank:
                exhibits = {item["id"] for item in row["evidence"]}
                self.assertEqual(set(row["checks"]["citations"]), exhibits)
                self.assertTrue(all(item["text"].startswith("Synthetic study exhibit.") for item in row["evidence"]))
                self.assertGreaterEqual(len(row["rubric"]), 3)
                self.assertNotIn(row["reference_answer"], row["prompt"])
                for number in row["checks"]["numbers"]:
                    self.assertIn("RESULT: <number> " + number["unit"], row["prompt"])

    def test_public_numeric_keys(self) -> None:
        numeric = {row["id"]: row["checks"]["numbers"][0]["value"] for row in load_public() if row["checks"]["numbers"]}
        self.assertEqual(numeric, {"p01": (16-4)/((22-16)/3), "p03": (11-3)+(20-18),
                                   "p06": (4*3.95-3.80)/3, "p08": 210-140-8, "p11": (6+1)/(8+2)*100})

    def test_private_numeric_keys_recompute_from_evidence(self) -> None:
        for seed in (0, 5, 176):
            for row in private_cases(seed, variants=4):
                if not row["checks"]["numbers"]:
                    continue
                first, second = (x["text"] for x in row["evidence"])
                family = row["family"]
                with self.subTest(seed=seed, family=family):
                    if family == "inverse-variance-clearance":
                        a, u, b, v = map(int, re.findall(r"(\d+) µm", first))
                        target = (a / u**2 + b / v**2) / (1/u**2 + 1/v**2)
                    elif family == "factorial-difference-in-differences":
                        off, a_on, b_on, both = map(int, re.findall(r"\) (\d+)", first))
                        target = both - b_on - a_on + off
                    elif family == "median-audit-replacement":
                        observations = ast.literal_eval(re.search(r"\[[0-9, ]+\]", first)[0])
                        old, edited = map(int, re.findall(r"\d+", second))
                        observations[observations.index(old)] = edited
                        target = median(observations)
                    elif family == "modular-clock-replay":
                        start, end, _, top = map(int, re.findall(r"\d+", first))
                        tick, period = map(int, re.findall(r"\d+", second))
                        self.assertEqual(top + 1, period)
                        target = ((end-start) % period) * tick
                    elif family == "irregular-force-displacement-integral":
                        coords = [(int(x), int(y)) for x, y in re.findall(r"\((\d+), (\d+)\)", first)]
                        target = sum((x2-x1)*(y2+y1)/2 for (x1, y1), (x2, y2) in zip(coords, coords[1:]))
                    else:
                        self.fail(f"Missing independent checker for {family}.")
                    self.assertAlmostEqual(row["checks"]["numbers"][0]["value"], target, places=10)

    def test_fresh_panel_replays_from_seed_and_contains_unique_packets(self) -> None:
        first = private_cases(495, 12)
        self.assertEqual(first, private_cases(495, 12))
        self.assertNotEqual(first, private_cases(496, 12))
        self.assertEqual(len({repr(row["evidence"]) for row in first}), len(first))
        for variants in (0, 13):
            with self.assertRaises(ValueError):
                private_cases(0, variants)

    def test_private_answer_key_exclusive_and_outside_tracked_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / "panel.jsonl"
            with patch("secrets.randbits", return_value=66232):
                self.assertEqual(write_private(private, variants=1), 12)
            before = private.read_bytes()
            self.assertEqual([json.loads(line) for line in before.splitlines()], private_cases(66232, 1))
            with self.assertRaises(FileExistsError):
                write_private(private)
            self.assertEqual(private.read_bytes(), before)
            (root / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "outside Git"):
                write_private(root / "wrong.jsonl")
            self.assertFalse((root / "wrong.jsonl").exists())
