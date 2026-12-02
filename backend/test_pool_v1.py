"""Offline admission and release tests. Publisher substitutes exist only in temporary directories."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jsonschema import ValidationError
from medha_local_llm.prepare_1b import prepare

from backend.medha_data_factory import pool, pool_checks, sandbox
from backend.medha_data_factory.pool_candidates import generate
from backend.medha_data_factory.pool_exclusion import decisions, fingerprint, match, protected
from backend.medha_data_factory.pool_products import body_hash, enforce_mixture, validate
from backend.medha_data_factory.pool_release import product_row, verify_release
from backend.medha_data_factory.pool_sources import CONFIG, admission, canonical, catalog, digest
from backend.medha_data_factory.shards import build_shards


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = json.loads(CONFIG.read_bytes())
        self.config["candidates"] = len(self.config["families"])
        self.args = self.root / "config.json"
        self.args.write_bytes(canonical(self.config))
        self.items = {r["family"]: r for r in generate(self.config)}
        self.images = self.config["verification_images"]
        # The test runner aborts any accidental network access.
        guard = mock.patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("live network"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_catalogue_rights_pin_credit_and_split(self):
        source = self.config["sources"][0]
        books = catalog()
        admission(source, books)
        books[source["book"]]["rights_status"] = "conditional"
        with self.assertRaises(PermissionError):
            admission(source, books)
        for key, value in [("sha256", "main"), ("credit", "wrong attribution"), ("split", "test")]:
            with self.subTest(key=key), self.assertRaises((PermissionError, ValueError)):
                admission(dict(source, **{key: value}), catalog())

    def test_dry_run_source_limit_and_root(self):
        target = self.root / "dry"
        self.assertEqual(pool.run(target, self.args, "offline", True)["max_output_bytes"], 4000000)
        self.assertFalse(target.exists())
        self.config["max_records"] = 1001
        self.args.write_bytes(canonical(self.config))
        with self.assertRaisesRegex(ValueError, "budget"):
            pool.settings(self.args)

    def test_privacy_covers_values_without_logging_matches(self):
        for value, reason in [
            ("demo@example.test", "personal_contact"),
            ("bad\x00text", "corrupt_text"),
            ("", "empty_or_minified"),
            ("postgres" + "ql://user:pass@localhost/db", "credential"),
        ]:
            self.assertEqual(pool_checks.inspect_text({"untrusted": [value]}), reason)
        self.assertIsNone(pool_checks.inspect_text({"program": "def f():\n    return 3"}))

    def test_exact_near_and_group_precedence(self):
        a = "Report the volume of four samples measured at 12 K"
        b = a.replace("12", "35")
        self.assertEqual(match(fingerprint(a), fingerprint(a.upper())), "exact")
        self.assertEqual(match(fingerprint(a), fingerprint(b)), "near")
        item = dict(record_id="x", prompt=a, split="test", family="one")
        other = dict(item, record_id="y", split="train", prompt="An independent question")
        self.assertEqual(decisions([other, item], [])["y"], "family_split_conflict")
        independent = dict(other, family="two", prompt=b)
        self.assertEqual(decisions([independent, item], [])["y"], "sealed_evaluation_overlap")

    def test_protects_real_bank_and_research_questions(self):
        from evals.capability.bank import load_tasks
        from evals.capability.research_cases import CASES

        bank, scope = protected()
        for text in [load_tasks()[0]["prompt"], CASES[0].question]:
            row = dict(record_id="x", split="train", family="original", prompt=text)
            self.assertEqual(decisions([row], bank)["x"], "protected_evaluation")
        self.assertEqual((scope["tasks"], scope["research_tasks"]), (210, 12))

    def test_blocked_source_stays_metadata_only(self):
        self.config["sources"] = [dict(self.config["sources"][0], credit="unreviewed attribution")]
        self.args.write_bytes(canonical(self.config))
        with mock.patch.object(pool, "acquire", side_effect=AssertionError("blocked content")):
            result = pool.run(self.root / "pool", self.args, "approved", False)
        self.assertEqual(result["counts"]["original_candidates"], 11)
        self.assertEqual(result["counts"]["real_source_records"], 0)
        audit = next((self.root / "pool").glob("*/source-audit.json"))
        self.assertEqual(json.loads(audit.read_bytes())["blockers"][0]["reason"], "unapproved_or_unreviewed_selection")

    def test_replay_receipt_binds_test_patch_tree_image_and_command(self):
        item = self.items["boundary-debug"]
        codes = iter([1, 0, 0])

        def isolated(directory, image, command, timeout_seconds):
            with tempfile.TemporaryDirectory() as target:
                tree = sandbox.snapshot(directory, Path(target))
            return dict(
                tree_sha256=tree,
                image=image,
                command=command,
                exit_code=next(codes),
                network_enabled=False,
                source_mount_read_only=True,
                worker_limits_available=True,
            )

        with mock.patch.object(sandbox, "verify_in_docker", side_effect=isolated):
            receipt = pool_checks.replay(item, self.images, 5)
        self.assertEqual(receipt["status"], "pass")
        pool_checks.verify_binding(item, receipt, self.images)
        for key in ("tree_sha256", "image", "command", "worker_limits_available"):
            tampered = copy.deepcopy(receipt)
            tampered["runs"]["build"][key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                pool_checks.verify_binding(item, tampered, self.images)
        for key in ("patch_sha256", "test_sha256"):
            with self.assertRaises(ValueError):
                pool_checks.verify_binding(item, dict(receipt, **{key: "0" * 64}), self.images)

    def test_generators_do_not_receive_sealed_records(self):
        a = list(generate(dict(self.config, candidates=100)))
        self.assertEqual(a, list(generate(dict(self.config, candidates=100))))
        self.assertNotIn("energy-balance", {i["family"] for i in a})
        for group in {r["family"] for r in a}:
            self.assertEqual(len({i["split"] for i in a if i["family"] == group}), 1)

    def test_reference_and_citation_tampering(self):
        for family in ("resistor-divider", "paired-measurements", "evidence-comparison", "boundary-conditions"):
            item = self.items[family]
            self.assertEqual(pool_checks.check(item)["status"], "pass")
            changed = dict(item, answer='{"status":"valid"}')
            self.assertEqual(pool_checks.check(changed)["status"], "fail")
        original = self.items["evidence-comparison"]
        self.assertEqual(pool_checks.check(dict(original, prompt="the reference was removed"))["status"], "fail")

    def test_honest_lineage_and_evidence_binding(self):
        item = self.items["interval-union"]
        row = product_row(item, "unit-fixture-v1")
        self.assertTrue(row["synthetic"])
        self.assertFalse(row["quality_checks"]["human_reviewed"])
        self.assertFalse(row["quality_checks"]["training_eligible"])
        receipt = pool_checks.check(item)
        with self.assertRaises(ValueError):
            pool_checks.verify_binding(dict(item, seed=7), receipt, self.images)
        with self.assertRaises(ValueError):
            pool_checks.verify_binding(item, dict(receipt, status="fail"), self.images)

    def test_invalid_conversation_trace_and_preference(self):
        row = product_row(self.items["tool-recovery"], "unit-fixture")
        for change in ("role", "observation", "call_id", "arguments"):
            bad = copy.deepcopy(row)
            event = bad["source_metadata"]["trajectory"]["events"][1]
            if change == "role":
                bad["messages"][0]["role"] = "assistant"
            else:
                event[change] = {
                    "observation": {"error": "unexpected"},
                    "call_id": "call-1",
                    "arguments": {"id": "wrong"},
                }[change]
            bad["provenance"]["content_sha256"] = body_hash(bad)
            with self.subTest(change=change), self.assertRaises((ValueError, ValidationError)):
                validate(bad, "sft")
        pref = product_row(self.items["boundary-conditions"], "fixture")
        pref["rejected"] = pref["chosen"]
        pref["provenance"]["content_sha256"] = body_hash(pref)
        with self.assertRaisesRegex(ValueError, "preference"):
            validate(pref, "preference")

    def test_product_shards_and_atomic_failure(self):
        rows = [product_row(self.items[f], "fixture") for f in ("boundary-debug", "boundary-conditions")]
        src = self.root / "input.jsonl"
        pool.jsonlines(src, rows)
        manifest = build_shards([src], self.root / "all")
        self.assertEqual({s["product"] for s in manifest["shards"]}, {"sft", "preference"})
        out = self.root / "single"
        with self.assertRaisesRegex(ValueError, "mixed"):
            build_shards([src], out, product="sft")
        self.assertEqual(list(out.iterdir()), [])
        rows[0]["messages"][0]["content"] = "tampered"
        pool.jsonlines(src, rows)
        with self.assertRaisesRegex(ValueError, "digest"):
            build_shards([src], out)

    def test_synthetic_ceiling(self):
        enforce_mixture([{"synthetic": True}] * 3 + [{}] * 17, 0.15)
        with self.assertRaises(ValueError):
            enforce_mixture([{"source_metadata": {"synthetic": True}}] * 4 + [{}] * 16, 0.15)

    def test_bounded_worker_and_cleanup_after_interrupt(self):
        src = self.root / "src"
        src.mkdir()
        (src / "math.py").write_text("result = 2 + 2")
        image = self.images["python"]
        with (
            mock.patch.dict(os.environ, MEDHA_VERIFICATION_IMAGES=image),
            mock.patch.object(sandbox, "worker_limits_available", return_value=True),
            mock.patch.object(sandbox.subprocess, "run") as cleanup,
        ):
            for result in [(0, "ok"), (124, ""), (126, ""), KeyboardInterrupt()]:
                with mock.patch.object(sandbox, "_run_bounded_process", side_effect=[result]) as launch:
                    if isinstance(result, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            sandbox.verify_in_docker(src, image, "python -I math.py")
                    else:
                        receipt = sandbox.verify_in_docker(src, image, "python -I math.py")
                        self.assertEqual(receipt["exit_code"], result[0])
                    argv = launch.call_args.args[0]
                    for flag in [
                        "--network=none",
                        "--read-only",
                        "--pull=never",
                        "--cap-drop=ALL",
                        "--user=65534:65534",
                        "--pids-limit=128",
                        "--cpus=1",
                        "--memory=1g",
                        "--security-opt=no-new-privileges",
                    ]:
                        self.assertIn(flag, argv)
                    self.assertEqual(cleanup.call_args.args[0], ["docker", "rm", "-f", argv[3]])
            with self.assertRaises(ValueError):
                sandbox.verify_in_docker(src, "python:latest", "true")

    @unittest.skipUnless(
        os.environ.get("MEDHA_POOL_DOCKER_INTEGRATION") == "1",
        "requires preinstalled digest images and an enforcing Docker host",
    )
    def test_real_pinned_python_and_javascript_replays(self):
        self.assertTrue(sandbox.worker_limits_available(), "Docker must enforce CPU, memory, swap and PID limits")
        for family in ("boundary-debug", "numeric-sort-debug"):
            with self.subTest(family=family):
                item = self.items[family]
                receipt = pool_checks.replay(item, self.images, 15)
                self.assertEqual(receipt["status"], "pass")
                pool_checks.verify_binding(item, receipt, self.images)

    def test_worker_denies_unenforced_limits_without_running_code(self):
        image = self.images["python"]
        with (
            mock.patch.dict(os.environ, MEDHA_VERIFICATION_IMAGES=image),
            mock.patch.object(
                sandbox, "_run_bounded_process", return_value=(0, "none false false false false")
            ) as call,
            mock.patch.object(sandbox.subprocess, "run"),
        ):
            report = sandbox.verify_in_docker(self.root, image, "exit 0")
            self.assertFalse(report["repository_code_executed"])
            self.assertEqual(report["exit_code"], 125)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.args[0][:2], ["docker", "info"])

    def test_links_and_workspace_limits(self):
        src = self.root / "src"
        src.mkdir()
        dest = self.root / "snapshot"
        dest.mkdir()
        (src / "link").symlink_to(self.args)
        with self.assertRaises(ValueError):
            sandbox.snapshot(src, dest)
        (src / "link").unlink()
        with (src / "oversize").open("wb") as f:
            f.truncate(8000001)
        with self.assertRaisesRegex(ValueError, "byte limit"):
            sandbox.snapshot(src, dest)
        image = self.images["python"]
        (src / "oversize").unlink()
        (src / "test.py").write_text("assert 2==2")
        with (
            mock.patch.dict(os.environ, MEDHA_VERIFICATION_IMAGES=image),
            mock.patch.object(sandbox, "worker_limits_available", side_effect=AssertionError("blocked before launch")),
        ):
            for files in ({"../outside": "0" * 64}, {"test.py": "0" * 64}):
                with self.assertRaises(ValueError):
                    sandbox.verify_in_docker(src, image, "python test.py", bound_files=files)

    def test_resume_integrity_and_independent_offline_reproduction(self):
        root = self.root / "pool"
        with mock.patch.object(pool, "acquire", side_effect=AssertionError("offline")):
            report = pool.run(root, self.args, "offline", False)
            self.assertEqual(report, pool.run(root, self.args, "offline", False))
            self.assertEqual(report, pool.run(self.root / "another", self.args, "offline", False))
        release = next(root.glob("*/release.json")).parent
        rows = [json.loads(line) for line in (release / "decisions.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), len({r["record_id"] for r in rows}))
        self.assertEqual(report["counts"]["exported"], 0)
        self.assertEqual(sum(report["breakdown"]["decision"].values()), len(rows))
        (release / "decisions.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "integrity"):
            verify_release(release)

    def test_interrupted_acquisition_and_train_only_native_vocabulary(self):
        # Local fixture pins and an explicit test-only admission substitute.
        texts = [
            "Thermal observation and repeated measurement. Independent calibrations have known uncertainty. " * 8,
            "Optical fixture reading with heldoutvaltoken. " * 8,
        ]
        sources = self.config["sources"][::2]
        for src, text in zip(sources, texts, strict=True):
            src["sha256"] = digest(text.encode())
        self.args.write_bytes(canonical(dict(self.config, sources=sources)))
        root = self.root / "synthetic-test-only"
        fetch = mock.Mock(side_effect=[(texts[0], 800), KeyboardInterrupt(), (texts[1], 500)])
        with mock.patch.object(pool, "admission"), mock.patch.object(pool, "acquire", fetch):
            with self.assertRaises(KeyboardInterrupt):
                pool.run(root, self.args, "approved", False)
            self.assertEqual(list(root.glob("*/release.json")), [])
            result = pool.run(root, self.args, "approved", False)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(result["counts"]["exported"], 2)
        release = next(root.glob("*/release.json")).parent
        base = release / "exports/pretraining"
        altered = json.loads((base / "validation.jsonl").read_text())
        altered["text"] = "Another validation passage contains a new word outside the tokenizer sample."
        altered["provenance"]["content_sha256"] = body_hash(altered)
        fixture = self.root / "validation.jsonl"
        pool.jsonlines(fixture, [altered])
        reference = prepare([base / "train.jsonl", fixture], self.root / "second-native", 280, 64000)
        self.assertEqual(
            (release / "native/tokenizer.json").read_bytes(), (self.root / "second-native/tokenizer.json").read_bytes()
        )
        self.assertEqual(reference["splits"]["train"], result["native_tokens"]["train"])
        self.assertEqual(reference["splits"]["validation"]["documents"], 1)


if __name__ == "__main__":
    unittest.main()
