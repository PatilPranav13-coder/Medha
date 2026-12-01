import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.research_comparison.collect import NoRedirect, chat_url, collect
from evals.research_comparison.protocol import digest


class CollectionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.packets = self.root / "requests.jsonl"
        self.row = {"id": "unit-1", "messages": [{"role": "system", "content": "Shared system"},
                    {"role": "user", "content": "Shared question"}], "max_output_tokens": 80,
                    "max_output_words": 35, "tools": [], "attempts": 1}
        self.row["request_sha256"] = digest(self.row)
        self.packets.write_text(json.dumps(self.row) + "\n")

    def test_provider_receives_only_shared_inputs_and_same_budget(self):
        seen = []

        def send(url, headers, payload, timeout):
            seen.append(payload)
            return ({"model": "dated", "content": [{"type": "text", "text": "Response"}],
                     "usage": {"output_tokens": 3}} if "system" in payload else
                    {"model": "dated", "choices": [{"message": {"content": "Response"}}], "usage": {"completion_tokens": 3}})

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "evaluation-fixture"}):
            for provider in ("anthropic", "openai_compat"):
                base = "http://localhost:8000/v1" if provider == "openai_compat" else ""
                output = self.root / (provider + ".jsonl")
                self.assertEqual(collect(self.packets, output, provider=provider, model="dated",
                                         base_url=base, send=send), (1, 0))
                self.assertEqual(json.loads(output.read_text())["output_tokens"], 3)
        self.assertEqual(seen[0]["messages"], seen[1]["messages"][1:])
        self.assertEqual(seen[0]["system"], seen[1]["messages"][0]["content"])
        self.assertEqual(seen[0]["max_tokens"], seen[1]["max_tokens"])

    def test_packet_integrity_output_exclusivity_errors_and_endpoint_rules(self):
        for bad in ("http://remote.invalid/v1", "https://user:key@remote.invalid", "file:///tmp/results"):
            with self.assertRaises(ValueError):
                chat_url(bad)
        def fail(*args):
            raise OSError("private details")
        dest = self.root / "answers.jsonl"
        opts = dict(provider="openai_compat", model="test", base_url="http://127.0.0.1:8000", send=fail)
        self.assertEqual(collect(self.packets, dest, **opts), (1, 1))
        self.assertNotIn("private details", dest.read_text())
        with self.assertRaises(FileExistsError):
            collect(self.packets, dest, **opts)
        self.row["messages"][1]["content"] = "changed"
        self.packets.write_text(json.dumps(self.row))
        with self.assertRaisesRegex(ValueError, "modified"):
            collect(self.packets, self.root / "other", **opts)

    def test_rejects_redirects_and_records_identity_substitution_as_failure(self):
        with self.assertRaisesRegex(ValueError, "redirect"):
            NoRedirect().redirect_request(None, None, 307, "", {}, "https://unexpected.invalid/")
        options = dict(provider="openai_compat", model="frozen-checkpoint", base_url="https://llm.invalid/v1",
                       send=lambda *args: {"model": "other-checkpoint"})
        out = self.root / "result.jsonl"
        self.assertEqual(collect(self.packets, out, **options), (1, 1))
        self.assertIsNone(json.loads(out.read_text())["answer"])
        self.row["messages"][1]["tool_calls"] = []
        self.row["request_sha256"] = digest({k: v for k, v in self.row.items() if k != "request_sha256"})
        self.packets.write_text(json.dumps(self.row))
        with self.assertRaises(ValueError):
            collect(self.packets, self.root / "rejected", **options)
