import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from jsonschema import Draft202012Validator

from backend.medha_data_factory.core import promote_reviewed_candidate

PACK = Path(__file__).resolve().parents[1] / "datasets" / "medha_dataset_starter_pack"
MODULE = importlib.util.spec_from_file_location("coding_curriculum_build", PACK / "coding_curriculum" / "build.py")
assert MODULE is not None and MODULE.loader is not None
curriculum = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(curriculum)


class CodingCurriculumTest(TestCase):
    def test_all_six_skills_replay_with_distinct_public_evaluation(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            report = curriculum.build(output)

            def rows(name: str) -> list[dict]:
                return [json.loads(line) for line in (output / f"{name}.jsonl").read_text().splitlines()]

            raw = rows("stage1_code_candidates")
            instructions = rows("stage2_instruction_candidates")
            repair, = rows("stage3_repository_candidates")
            reference, = rows("stage4_reference_trajectories")
            public = rows("public_smoke_evaluation")
            schema = json.loads((PACK / "schemas" / "pretraining.schema.json").read_text())
            for row in raw:
                Draft202012Validator(schema).validate(row)
            self.assertEqual({row["language"] for row in raw}, {"python", "java", "cpp", "javascript"})
            self.assertEqual(set(report["skills"]), {row["skill"] for row in public})
            self.assertEqual(report["verified_exercises"], 15)
            self.assertEqual(report["medha_generated_trajectories"], 0)
            self.assertEqual(report["approved_training_records"], 0)
            candidates = instructions + [repair, reference]
            self.assertTrue({r["family_id"] for r in candidates}.isdisjoint(r["family_id"] for r in public))
            self.assertTrue(all(row["training_eligible"] is False for row in candidates + public))
            self.assertTrue(all(row["provenance"]["usage_status"] == "hold" for row in candidates + public + raw))
            for row in [repair, reference]:
                self.assertEqual(row["fixture"]["base_sha256"], curriculum.digest(row["fixture"]["base_files"]))
                events = {event["label"]: event["exit_code"] for event in row["verification"]["events"]
                          if event["type"] == "command"}
                self.assertEqual(events["reproduce regression"], 1)
                self.assertEqual(events["verify reference behavior"], 0)
                self.assertEqual(events["preserve existing behavior"], 0)
            self.assertEqual(reference["actor"], "reference_replay")
            self.assertEqual(reference["verification"]["events"][-1]["type"], "completion")
            approved_index = {"usage_status": "approved", "dataset_split": "train"}
            with self.assertRaisesRegex(PermissionError, "Evaluation/test"):
                promote_reviewed_candidate(public[0], {}, approved_index)
            with self.assertRaisesRegex(PermissionError, "Reference replays"):
                promote_reviewed_candidate(reference, {}, approved_index)
            testing, = [r for r in instructions if r["skill"] == "testing"]
            self.assertTrue(any(e["label"] == "reject seeded defective implementation" and e["exit_code"] == 1
                                for e in testing["verification"]["events"]))

    def test_rejects_cross_split_leakage_and_unsafe_fixture_path(self):
        spec = {"pretraining": [{"id": "raw", "text": "same code"}],
                "cases": [{"id": "evaluation", "split": "public_eval", "base": {"test.py": "same code\n"}}]}
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            curriculum.validate_fixture_splits(spec)
        with TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "invalid fixture path"):
            curriculum.write_files(Path(folder), {"../outside.py": "pass\n"})

    def test_stage_sources_resolve_to_pinned_held_registry_entries(self):
        stages = json.loads((PACK / "config" / "coding_training_stages.json").read_text())["stages"]
        sources = json.loads((PACK / "config" / "software_engineering_sources.json").read_text())["sources"]
        lookup = {source["source_id"]: source for source in sources}
        self.assertEqual([stage["stage"] for stage in stages], [1, 2, 3, 4])
        for stage in stages[:3]:
            self.assertTrue(stage["registry_sources"])
            for source_id in stage["registry_sources"]:
                self.assertRegex(lookup[source_id]["revision"], r"^[a-f0-9]{40}$")
                self.assertEqual(lookup[source_id]["usage_status"], "hold")
        self.assertFalse(stages[-1]["reference_replays_are_training_eligible"])
