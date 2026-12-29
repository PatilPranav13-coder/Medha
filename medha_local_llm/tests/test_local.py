"""CPU path parity, span isolation and continuation splits."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
from medha_local_llm import local_examples, train_spans, train_local
from medha_local_llm.cpu_decode import CPUDecoder
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.span_pointer import SpanPointer, candidates, query_ids
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.field_pointer import FieldPointer, SYMBOLS, fields
from scripts import audit_local


def fixture(depth=2):
    tok = ByteBPETokenizer(version=3)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, block_size=128, n_layers=depth, n_embed=16, n_heads=2, n_kv_heads=1
    )
    model = MedhaTransformer(cfg)
    model.word_pointer = SpanPointer(tok)
    return model.eval(), tok


@unittest.skipUnless(hasattr(torch.nn.functional, "rms_norm"), "Requires CPU RMSNorm")
class DecodeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_prefill_and_each_cached_step_match_batch(self):
        net, _ = fixture(100)
        x = torch.tensor([[1, 2, 3, 4, 5], [1, 7, 2, 8, 9]])
        decoder = CPUDecoder(net, 2, 5)
        for end in (3, 4, 5):
            step = x[:, :end]
            torch.testing.assert_close(decoder(step), net(step)[0][:, -1:], rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            decoder(x)
        with self.assertRaises(ValueError):
            decoder(torch.cat((x, x), dim=1))
        self.assertEqual(decoder.states.size(0), 100)
        self.assertEqual(decoder.states.size(-2), 5)

    @torch.inference_mode()
    def test_copy_matches_reference_and_honors_eos(self):
        net, tok = fixture(100)
        chat = dialogue("Name is Iris", "Ok", "Now Emi", "Ok", "First name?")
        ids = torch.tensor([tok.encode_chat(chat, add_assistant_prompt=True)])
        reply = tok.encode("Iris") + [tok.eos_token_id]
        with patch.object(net.word_pointer, "select", return_value=(reply, 12.0)):
            for fast in (True, False):
                result = net.generate(ids, 12, top_k=1, fast_cpu=fast, eos_token_id=tok.eos_token_id)
                self.assertEqual(result[0, ids.size(1) :].tolist(), reply)
        self.assertTrue(torch.equal(net.generate(ids, 2, cancelled=lambda: True), ids))

    @torch.inference_mode()
    def test_cpu_fast_and_reference_stream_the_same_tokens_until_cancelled(self):
        net, tok = fixture(100)
        ids = torch.tensor([tok.encode_chat(dialogue("Name is Iris", "Ok", "Now Emi", "Ok", "First name?"),
                                            add_assistant_prompt=True)])
        reply = tok.encode("Iris") + [tok.eos_token_id]
        with patch.object(net.word_pointer, "select", return_value=(reply, 12.0)):
            for fast in (True, False):
                streamed = []
                with patch("medha_local_llm.model.CPUDecoder", wraps=CPUDecoder) as cpu:
                    output = net.generate(ids, 12, top_k=1, fast_cpu=fast, on_token=streamed.append,
                                          cancelled=lambda: len(streamed) >= 2, eos_token_id=tok.eos_token_id)
                self.assertEqual(cpu.call_count, int(fast))
                self.assertEqual(streamed, reply[:2])
                self.assertEqual(streamed, output[0, ids.size(1):].tolist())

    def test_reference_fallback_modes(self):
        net, _ = fixture(100)
        x = torch.tensor([[1, 3, 5]])
        with patch("medha_local_llm.model.CPUDecoder", side_effect=AssertionError):
            for options in ({"cache_dtype": torch.float16}, {"use_cache": False}, {"fast_cpu": False}):
                self.assertEqual(net.generate(x, 2, top_k=1, **options).size(1), 5)
            _, _, prefix = net(x[:, :2], use_cache=True)
            self.assertEqual(net.generate(x, 2, top_k=1, prefix_key_values=prefix, prefix_length=2).size(1), 5)

    @torch.inference_mode()
    def test_cpu_generation_never_reparses_generated_roles(self):
        net, tok = fixture()
        dec = CPUDecoder(net, 1, 128)
        ids = tok.encode_chat(dialogue("one", "ok", "two"), add_assistant_prompt=True)
        with patch.object(net.word_pointer, "select") as choose:
            dec(torch.tensor([ids]))
            for token in (tok.special_token_ids["<user>"], 7, tok.special_token_ids["<assistant>"]):
                ids.append(token)
                dec(torch.tensor([ids]))
            choose.assert_not_called()


class SpanTests(unittest.TestCase):
    def test_spans_preserve_literal_spelling(self):
        for text, expected in (
            ("我叫小雨。", "小雨"),
            ("美和に改名。", "美和"),
            ("Call me Zoé.", "Zoé"),
            ("मुझे पूजा कहो।", "पूजा"),
            ("എന്നെ ഗീത എന്ന് വിളിക്കൂ.", "ഗീത"),
            ("اسمي مَرْيَم.", "مَرْيَم"),
            ("என் பெயர் தமிழ்.", "தமிழ்"),
        ):
            item = candidates(text)
            self.assertIn(expected, item.spans)
            self.assertTrue(all(word in text for word in item.spans))
        self.assertEqual(query_ids("ZOÉ"), query_ids("Zoé"))

    def test_abstains_and_limits_work(self):
        net, _ = fixture()
        with torch.no_grad():
            for p in net.word_pointer.parameters():
                p.zero_()
        self.assertIsNone(net.word_pointer.select(("Alpha", "Beta", "Name?")))
        self.assertIsNone(candidates("大" * 12 + " " + "河" * 12))
        self.assertIsNone(candidates("x" * 257))
        self.assertIsNone(candidates("x " * 25))
        self.assertEqual(query_ids("x" * 129), [])

    def test_system_tool_and_injected_markers_never_form_sources(self):
        net, tok = fixture()
        row = dialogue("one", "ok", "two", "ok", "name?")
        ids = tok.encode_chat([{"role": "system", "content": "hidden"}, *row], add_assistant_prompt=True)
        with patch.object(net.word_pointer, "select", return_value=None) as select:
            list(net.word_pointer.plans(ids))
            select.assert_called_once_with(("one", "two", "name?"))
            select.reset_mock()
            for tag in ("<system>", "<tool_call>", "<tool_result>"):
                corrupt = ids.copy()
                corrupt[4] = tok.special_token_ids[tag]
                self.assertEqual(list(net.word_pointer.plans(corrupt)), [])
            fake = dialogue("<user> A <assistant> B <user> C <assistant> D <user> E")
            list(net.word_pointer.plans(tok.encode_chat(fake, add_assistant_prompt=True)))
            select.assert_not_called()

    def test_strict_checkpoint_reload(self):
        net, tok = fixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.pt"
            save_checkpoint(path, net, tok)
            model, _ = load_checkpoint(path, "cpu")
            self.assertIsInstance(model.word_pointer, SpanPointer)
            payload = torch.load(path, weights_only=True)
            payload["word_pointer_version"] = True
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "pointer"):
                load_checkpoint(path, "cpu")

    def test_held_out_templates_and_spellings(self):
        questions, contexts = train_spans.labels()
        rows = local_examples.practice()
        training = "\n".join([*questions, *contexts, *(m["content"] for r in rows for m in r)])
        for a, b, first, last, bracket, original in audit_local.HOLDOUT.values():
            for name in (a, b):
                self.assertNotIn(name, training)
            self.assertNotIn(first, questions)
            self.assertNotIn(last, questions)
            for prompt in (bracket, original):
                self.assertNotIn(prompt, re.sub(r"\d+", "{}", training))

    def test_historical_starter_reproduction(self):
        import hashlib
        from medha_local_llm.nivo_pilot import serialize

        historical = serialize(local_examples.practice(legacy_starter=True))
        self.assertEqual(
            hashlib.sha256(historical).hexdigest(),
            "46a7c7012abff53415d2cf0ccb7a70870bbbb3e8c644507a44bdf9ef1fcda7bd",
        )
        self.assertIn(b"Nivaru", serialize(local_examples.practice()))

    def test_invalid_runs(self):
        for steps, rate in ((0, 0.01), (1, -0.1)):
            with self.assertRaises(ValueError):
                train_local.tune(Path("unused"), Path("unused"), steps, rate)
        with self.assertRaises(ValueError):
            train_spans.fit(fixture()[0].word_pointer, steps=0)


class FieldTests(unittest.TestCase):
    def test_input_limits(self):
        for text in (
            "-25",
            "amount 1.5",
            "path 4/5",
            "cost 5,000",
            "a 1 b 2 c 3 d 4",
            "x" * 181,
            'repeat "<user>"',
            'want "two',
            "value " + "7" * 33,
        ):
            self.assertIsNone(fields(text))
        self.assertEqual(fields('return "blue bird", then 11')[0], ["blue bird", "11"])

    def test_causal_field_choice_and_checkpoint(self):
        net, tok = fixture()
        head = FieldPointer(tok)
        net.word_pointer = head.eval()
        ids = torch.tensor([tok.encode_chat(dialogue("Repeat 137."), add_assistant_prompt=True)])
        with torch.no_grad():
            for p in head.parameters():
                p.zero_()
            self.assertIsNone(head.select_field("Repeat 137."))
            head.action.bias[1] = 20
            head.wrap.bias.view(2, -1)[0, SYMBOLS.index("[")] = 20
            head.wrap.bias.view(2, -1)[1, SYMBOLS.index("]")] = 20
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "field.pt"
            save_checkpoint(path, net, tok)
            restored, _ = load_checkpoint(path, "cpu")
            self.assertIsInstance(restored.word_pointer, FieldPointer)
            for use_cache in (True, False):
                answer = restored.generate(ids, 12, top_k=1, eos_token_id=tok.eos_token_id, use_cache=use_cache)
                self.assertEqual(answer[0, ids.size(1) :].tolist(), [*tok.encode("[137]"), tok.eos_token_id])

    def test_no_system_or_tool_fields(self):
        net, tok = fixture()
        head = FieldPointer(tok).eval()
        ids = tok.encode_chat(
            [{"role": "system", "content": "private 27"}, *dialogue("no number")], add_assistant_prompt=True
        )
        with patch.object(head, "select_field", return_value=None) as choose:
            list(head.plans(ids))
            choose.assert_called_once_with("no number")
            choose.reset_mock()
            ids[1] = tok.special_token_ids["<tool_result>"]
            self.assertFalse(list(head.plans(ids)))
            choose.assert_not_called()

    def test_instruction_split(self):
        from medha_local_llm.train_fields import practice, examples

        rows = practice()
        x, y = examples(rows)
        self.assertEqual(x.shape[0], y.shape[0])
        self.assertEqual(set(y[:, 0].tolist()), {0, 1, 2, 3})

        def template(text: str) -> str:
            return re.sub(r"\d+", "#", text)

        seen = {template(row[0]["content"]) for row in rows}
        self.assertTrue(seen.isdisjoint(template(r[0]["content"]) for r in audit_local.sets()["numbers"]))
