"""Offline regression tests for matched requests, blinded judging and paired accounting."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from evals.research_comparison.protocol import blind, prepare, rows, write_rows
from evals.research_comparison.report import _interval, diagnostics, score


BANK = Path(__file__).with_name("cases_public.jsonl")


class ComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "study"
        self.cases = rows(BANK)[:4]
        self.bank = self.root / "bank.jsonl"
        write_rows(self.bank, self.cases)
        prepare(self.bank, self.run, words=100, tokens=300)

    def answers(self, name: str, **changes: dict) -> Path:
        result = []
        for r in rows(self.run / "answers.template.jsonl"):
            result.append({**r, "answer": "A fixture answer citing [E1] and [E2].", "output_tokens": 14,
                           **changes.get(r["id"], {})})
        path = self.root / name
        write_rows(path, result)
        return path

    def pair(self, left: Path | None = None, right: Path | None = None) -> list[dict]:
        blind(self.run, left or self.answers("left"), right or self.answers("right"), "left-model-v1", "right-model-v2")
        return rows(self.run / "pairing" / "reviewer" / "judgments.template.jsonl")

    def judge(self, votes: list[dict]) -> dict:
        path = self.root / "judgments.jsonl"
        write_rows(path, votes)
        return score(self.run, path, self.root / "report")

    def test_no_keys_or_rubric_in_identical_exported_requests(self):
        packets = rows(self.run / "requests.jsonl")
        for case, packet in zip(self.cases, packets):
            serialized = json.dumps(packet, ensure_ascii=False)
            self.assertNotIn(case["reference_answer"], serialized)
            self.assertNotIn(case["rubric"][0], serialized)
            self.assertEqual(packet["max_output_tokens"], 300)
            self.assertEqual(packet["max_output_words"], 100)
            self.assertEqual(packet["attempts"], 1)
            self.assertEqual(packet["tools"], [])
        with self.assertRaisesRegex(ValueError, "new output"):
            prepare(self.bank, self.run)

    def test_blind_review_balances_answer_position_and_hides_model_ids(self):
        self.pair()
        mapping = json.loads((self.run / "pairing" / "coordinator" / "pairing.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(k["A"] == "left" for k in mapping["keys"].values()), 2)
        packets = rows(self.run / "pairing" / "reviewer" / "packets.jsonl")
        self.assertEqual({p["pair_id"] for p in packets}, set(mapping["keys"]))
        for packet in packets:
            self.assertNotIn("left-model-v1", str(packet))
            self.assertNotIn("right-model-v2", str(packet))
            self.assertNotIn("id", packet)

    def test_mismatched_or_repeated_submissions_rejected(self):
        left, right = self.answers("left"), self.answers("right")
        data = rows(right)
        for name, bad in (("wrong", [{**data[0], "request_sha256": "0"}]), ("repeat", [data[0], data[0]]),
                          ("alien", [{**data[0], "id": "unrecognized"}])):
            with self.subTest(name=name):
                path = self.root / name
                write_rows(path, bad)
                with self.assertRaises(ValueError):
                    blind(self.run, left, path, "M", "C")
                self.assertFalse((self.run / "pairing").exists())
        with self.assertRaisesRegex(ValueError, "independently"):
            blind(self.run, left, left, "M", "C")

    def test_mutating_request_invalidates_study(self):
        path = self.run / "requests.jsonl"
        packets = rows(path)
        packets[0]["messages"][1]["content"] += "Answer differently."
        path.unlink()
        write_rows(path, packets)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.pair()

    def test_limits_errors_and_omissions_stay_in_coverage(self):
        ids = [c["id"] for c in self.cases]
        left = self.answers("left", **{ids[0]: {"answer": "a " * 101}, ids[1]: {"answer": None, "error": "timeout"},
                                       ids[2]: {"output_tokens": 301}})
        right = self.root / "right"
        write_rows(right, [])
        votes = self.pair(left, right)
        self.assertEqual(votes, [])
        report = self.judge(votes)
        self.assertEqual(report["coverage"]["left"], {"output_limit": 2, "generation_error": 1, "ok": 1})
        self.assertEqual(report["coverage"]["right"], {"missing": 4})
        self.assertEqual(report["attempted_cases"], 4)
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["family_preferences"])

    def test_complete_votes_unblind_to_correct_model_and_preserve_ties(self):
        votes = self.pair()
        pairing = self.run / "pairing" / "coordinator" / "pairing.json"
        key = json.loads(pairing.read_text(encoding="utf-8"))["keys"]
        for i, vote in enumerate(votes):
            vote["winner"] = "tie" if i == 0 else ("A" if key[vote["pair_id"]]["A"] == "left" else "B")
            vote["reason"] = "Synthetic decision exercises the scorer."
        report = self.judge(votes)
        self.assertEqual(report["case_preferences"], {"left": 3, "right": 0, "tie": 1})
        self.assertEqual(report["status"], "complete_on_this_bank")
        self.assertIsNotNone(report["family_preferences"])
        self.assertTrue((self.root / "report" / "report.md").is_file())
        self.assertEqual(json.loads((self.root / "report" / "report.json").read_text()), report)

    def test_unknown_duplicate_unreasoned_or_unblinded_vote(self):
        votes = self.pair()
        for i, bad in enumerate(([votes[0], votes[0]], [{"pair_id": "other", "winner": None}],
                                 [{**votes[0], "winner": "A", "reason": ""}])):
            path = self.root / f"bad-{i}"
            write_rows(path, bad)
            with self.assertRaises(ValueError):
                score(self.run, path)
        votes[0].update(winner="unblinded", reason="The answer self-identified.")
        report = self.judge(votes)
        self.assertEqual(report["unblinded_pairs"], 1)
        self.assertEqual(report["judged_pairs"], 0)
        self.assertIsNone(report["family_preferences"])

    def test_corrupted_reviewer_packet_cannot_be_scored(self):
        votes = self.pair()
        path = self.run / "pairing" / "reviewer" / "packets.jsonl"
        packets = rows(path)
        packets[0]["A"] = "Altered after export"
        path.unlink()
        write_rows(path, packets)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.judge(votes)

    def test_numeric_and_citation_checks_detect_unit_and_false_source(self):
        case = self.cases[0]
        n = case["checks"]["numbers"][0]
        cited = " ".join(f"[{c}]" for c in case["checks"]["citations"])
        answer = {"answer": f"{cited}\nRESULT: {n['value']} {n['unit']}"}
        self.assertEqual(diagnostics(case, answer), {"quantity_and_unit": True, "exhibit_ids": True})
        answer["answer"] += "\n[E999]"
        self.assertFalse(diagnostics(case, answer)["exhibit_ids"])
        self.assertFalse(diagnostics(case, answer)["quantity_and_unit"])
        self.assertFalse(diagnostics(case, {"answer": cited + " [E1, E999]"})["exhibit_ids"])
        self.assertFalse(diagnostics(case, {"answer": "RESULT: 100 ubits"})["quantity_and_unit"])

    def test_uncertainty_counts_only_decisive_families(self):
        self.assertIsNone(_interval(0, 0))
        lo, hi = _interval(1, 0)
        self.assertLess(lo, 0.5)
        self.assertTrue(math.isclose(hi, 1.0))
