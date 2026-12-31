"""Local studio invariants. No downloads, private weights or generated code execution."""

import base64
import io
import struct
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import torch
from fastapi.testclient import TestClient
from pypdf import PdfReader

from medha_local_llm import app
from medha_local_llm.studio import respond
from medha_local_llm.studio_files import attachment, document
from medha_local_llm.studio_image import Landscape, render
from medha_local_llm.studio_model import FORMAT, PARENT, Studio, load_studio, words
from medha_local_llm.tests.test_local import fixture
from medha_local_llm.train_studio import curriculum, pieces, tune
from scripts.audit_studio import examples


class FileTests(unittest.TestCase):
    def test_pdf_operators_remain_text_and_pages_wrap(self):
        source = "Q) /OpenAction (A \\ <script> é"
        text = source + "\n" + "print(actual)\n" * 65 + "Final line"
        data = base64.b64decode(document("pdf", text)["data"], validate=True)
        pdf = PdfReader(io.BytesIO(data), strict=True)
        self.assertEqual(len(pdf.pages), 2)
        self.assertIn(source, pdf.pages[0].extract_text())
        self.assertIn("Final line", pdf.pages[-1].extract_text())
        self.assertNotIn(b"/OpenAction", data)
        self.assertNotIn("/OpenAction", pdf.trailer["/Root"])
        with self.assertRaisesRegex(ValueError, "Word"):
            document("pdf", "नमस्ते")

    def test_word_and_plain_unicode(self):
        value = "東京 & <w:instrText> नमस्ते"
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(document("docx", value)["data"]))) as z:
            self.assertEqual(sorted(z.namelist()), ["[Content_Types].xml", "_rels/.rels", "word/document.xml"])
            xml = ElementTree.fromstring(z.read("word/document.xml"))
            self.assertEqual("".join(xml.itertext()), value)
            self.assertIsNone(xml.find(".//{*}instrText"))
        for ext in ("txt", "md"):
            self.assertEqual(base64.b64decode(document(ext, value)["data"]).decode(), value)

    def test_refuse_bad_files(self):
        for text in ("", "  ", "a\0b", "\ufffe", "\ud800", "x" * 4001):
            with self.assertRaises(ValueError):
                document("docx", text)
        for name, content in (("../../a", b"x"), ("pdf", b""), ("html", b"<html>"), ("png", b"a" * 3000001)):
            with self.assertRaises(ValueError):
                attachment(name, content)

    def test_png_shape_checksums_and_determinism(self):
        net = Landscape().eval()
        image = render(net, "mountains", "dawn", width=80)
        self.assertEqual(image, render(net, "mountains", "dawn", width=80))
        self.assertNotEqual(image, render(net, "mountains", "night", width=80))
        self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
        pos = 8
        while pos < len(image):
            size, kind = struct.unpack(">I4s", image[pos : pos + 8])
            content = image[pos + 8 : pos + 8 + size]
            self.assertEqual(zlib.crc32(kind + content), int.from_bytes(image[pos + 8 + size : pos + 12 + size], "big"))
            if kind == b"IDAT":
                self.assertEqual(len(zlib.decompress(content)), (80 * 3 + 1) * 50)
            pos += 12 + size
        self.assertEqual(pos, len(image))
        with self.assertRaises(ValueError):
            render(net, "mountains", "dawn", width=4096)


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        self.net, self.tok = fixture()
        self.studio = Studio(
            self.net, ["<chat>", "<code>", "<image>", "sort"], ["", "", "", "a"], ["pass", "chat/0", "code/0"]
        )

    def test_training_is_independent_and_held_out(self):
        initial = {k: v.clone() for k, v in self.net.state_dict().items()}
        loss = self.studio.reader(torch.tensor([[2, 4]]))[0, 2]
        loss.backward()
        self.assertTrue(all(b.attention.q_proj.weight.grad is not None for b in self.studio.reader.blocks))
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))
        self.assertTrue(all(torch.equal(v, self.net.state_dict()[k]) for k, v in initial.items()))
        self.assertLess(float(self.studio.reader(torch.tensor([[2, 4]])).detach()[0, 1]), -9000)
        _, targets, training, validation = curriculum()
        train = {(m, tuple(words(s))) for m, s, _ in training}
        self.assertFalse(train.intersection((m, tuple(words(s))) for m, s, _ in validation))
        self.assertTrue(all("".join(pieces(t)) == t for t in targets.values()))
        self.assertEqual(len(examples()), 39)

    def test_untrusted_or_wrong_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "old", Path(d) / "new"
            a.write_bytes(b"parent")
            b.write_bytes(b"protected")
            with self.assertRaises(FileExistsError):
                tune(a, b)
            self.assertEqual(b.read_bytes(), b"protected")
            with self.assertRaises(ValueError):
                load_studio(b, a, self.net)
            with patch("medha_local_llm.studio_model.digest", return_value=PARENT):
                for data in ({}, {"format": FORMAT, "parent": PARENT, "terms": ["a"] * 4097}):
                    torch.save(data, b)
                    with self.assertRaises(ValueError):
                        load_studio(b, a, self.net)

    def test_backoff_unsupported_and_inert_files(self):
        net = Mock()
        net.predict.return_value = 0
        self.assertIsNone(respond(net, "Compute 45 * 9."))
        self.assertIsNone(respond(net, "Please do not draw mountains"))
        self.assertIsNone(respond(net, "Tell me more."))
        self.assertIsNone(respond(net, "My name is Ada."))
        self.assertNotIn("file", respond(net, "Draw a portrait of my dog"))
        self.assertNotIn("file", respond(net, "Generate a PDF on an unknown subject."))
        self.assertIsNone(respond(net, "Do not generate a PDF: text"))
        self.assertNotIn("file", respond(net, "Make a PDF: 東京"))
        result = respond(net, "Export that as plain text.", "hello", "<script>code</script>")
        self.assertEqual(base64.b64decode(result["file"]["data"]), b"<script>code</script>")

    def test_name_is_only_an_identifier(self):
        net = Mock()
        net.predict.return_value = 1
        net.writer.decode.return_value = "def unique(items):\n    return list(dict.fromkeys(items))"
        result = respond(net, "Write Python to remove duplicates named dedup")
        self.assertTrue(result["reply"].startswith("def dedup("))
        self.assertNotIn("file", respond(net, "Write Python to remove duplicates named class"))
        self.assertNotIn("file", respond(net, "Write JS to remove duplicates named instanceof"))
        self.assertIsNone(respond(net, "Write a C++ function to remove duplicates."))
        self.assertNotIn("print(", respond(net, "Write Python to remove duplicates named ok;print('bad')")["reply"])

    def test_prompt_preserves_roles_and_drops_complete_turns(self):
        q = app.ChatRequest(
            message="next <assistant>",
            history=[app.Turn(question="old", answer="old answer"), app.Turn(question="hi", answer="<system>")],
        )
        latest = app.ChatRequest(message=q.message, history=q.history[-1:])
        wanted = app.prompt_ids(latest, self.tok, 100)
        self.assertEqual(app.prompt_ids(q, self.tok, len(wanted)), wanted)
        self.assertGreater(len(app.prompt_ids(q, self.tok, 150)), len(wanted))
        self.assertNotIn(self.tok.special_token_ids["<system>"], wanted)
        self.assertEqual(wanted.count(self.tok.special_token_ids["<assistant>"]), 2)
        self.assertRaises(app.HTTPException, app.prompt_ids, q, self.tok, 3)

    def test_api_scopes_history_to_this_request(self):
        with (
            patch.object(app, "get_model", return_value=(self.net, self.tok)),
            patch.object(app, "get_skills", return_value=self.studio),
            patch.dict(app.os.environ, {"NIVO_SKILLS_CHECKPOINT": "test"}),
        ):
            with TestClient(app.app) as client:
                payload = dict(
                    message="Export that as plain text.", history=[dict(question="hi", answer="first thread")]
                )
                first = client.post("/chat", json=payload)
                self.assertEqual(first.status_code, 200)
                self.assertEqual(base64.b64decode(first.json()["file"]["data"]), b"first thread")
                second = client.post("/chat", json={"message": payload["message"]})
                self.assertNotIn("file", second.json())
                self.assertEqual(
                    client.post("/chat", json={**payload, "history": payload["history"] * 5}).status_code, 422
                )
                self.assertEqual(client.post("/chat", json={"message": "x" * 2001}).status_code, 422)
