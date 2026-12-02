"""Checks for source mathematics, context boundaries, rights and training record integrity."""
from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import torch

from datasets.multidisciplinary_papers.equations import CLOSE, MML, OPEN, Unsupported, blocks, formula
from datasets.multidisciplinary_papers.prepare import extract, replay, sha
from medha_local_llm.science_corpus import CHUNK, Source, verified_chunks
from medha_local_llm.tests.test_multidisciplinary_papers import ACC, DOI, META, XML
from medha_local_llm.tokenizer import ByteBPETokenizer
from scripts.verify_equation_streams import decoded_documents, measure
from scripts.prepare_scientific_release import combine

NAMESPACE = MML[1:-1]


def math(body: str) -> str:
    return f'<math xmlns="{NAMESPACE}">{body}</math>'


class EquationTests(unittest.TestCase):
    def test_two_locks_cannot_count_a_second_id_for_the_same_doi(self) -> None:
        data, row = extract(ACC,DOI,"physics","train",json.dumps(META).encode(),XML)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = [root/"first",root/"second"]
            for i, path in enumerate(sources):
                path.mkdir()
                (path/row["path"]).write_bytes(data)
                entry = dict(row,id=f"source-{i}",doi=DOI.upper() if i else DOI)
                (path/"sources.json").write_text(json.dumps({"version":1,"sources":[entry]}))
            with self.assertRaisesRegex(ValueError,"Repeated paper DOI"):
                combine(sources,root/"inputs")

    def test_decode_delimiters_and_distinguish_relations_from_symbols(self) -> None:
        tok = ByteBPETokenizer([])
        data = OPEN+"x"+CLOSE+", "+OPEN+"x = 12"+CLOSE
        ids = [tok.bos_token_id,*tok.encode(data),tok.eos_token_id]
        stats = measure(decoded_documents(torch.tensor(ids),tok))
        self.assertEqual((stats["relations"],stats["math_spans"],stats["documents"]),(1,2,1))
        for bad in (ids[1:],ids[:-1],[tok.bos_token_id,*ids]):
            with self.assertRaises(ValueError):
                list(decoded_documents(torch.tensor(bad),tok))
        with self.assertRaises(ValueError):
            measure([OPEN+"x", " = 12"+CLOSE])
        with self.assertRaises(ValueError):
            measure([OPEN+"x"+OPEN+"z"+CLOSE+CLOSE])
        self.assertNotEqual(stats["ordered_math_sha256"],measure([data.replace("12","13")])["ordered_math_sha256"])

    def test_nesting_scripts_fractions_limits_and_fences(self) -> None:
        expr = math('<mrow><msub><mi>x</mi><mi>i</mi></msub><mo>=</mo><mfrac><msqrt><mi>a</mi></msqrt>'
                    '<msup><mi>b</mi><mn>2</mn></msup></mfrac></mrow>')
        self.assertEqual(formula(ET.fromstring(expr)), OPEN + r"{x}_{i} = \frac{\sqrt{a}}{{b}^{2}}" + CLOSE)
        for node, expected in (
            ('<mroot><mi>x</mi><mn>3</mn></mroot>', r"\sqrt[3]{x}"),
            ('<mfenced open="[" close="]" separators=";"><mi>x</mi><mi>y</mi></mfenced>', "[x;y]"),
            ('<msubsup><mi>y</mi><mi>i</mi><mn>2</mn></msubsup>', "{y}_{i}^{2}"),
            ('<munder><mo>∑</mo><mi>i</mi></munder>', r"\underset{i}{∑}"),
            ('<mi mathvariant="bold">B</mi>', r"\mathbf{B}")):
            self.assertEqual(formula(ET.fromstring(math(node))), OPEN + expected + CLOSE)
        table = '<mtable><mtr><mtd><mn>1</mn></mtd><mtd><mn>2</mn></mtd></mtr></mtable>'
        doc = math(table).replace('<math ', '<math overflow="scroll" altimg="unused.png" ')
        self.assertEqual(formula(ET.fromstring(doc)), OPEN+r"\begin{matrix}1 & 2\end{matrix}"+CLOSE)
        spaced = math('<mi>x</mi><mspace width="1em"/><mo>=</mo><mn>2</mn>')
        self.assertIn("x",formula(ET.fromstring(spaced)))

    def test_primary_math_only_and_whole_unsupported_blocks_omitted(self) -> None:
        m = math("<mrow><mi>x</mi><mo>=</mo><mn>3</mn></mrow>")
        xml = ET.fromstring(f'<body><p>Before <inline-formula><alternatives>{m}<tex-math>ALTERNATE</tex-math>'
                            '</alternatives></inline-formula> after.</p>'
                            '<disp-formula><label>(4)</label>' + m + '</disp-formula>'
                            f'<fig><p>reused figure <inline-formula>{m}</inline-formula></p></fig>'
                            '<p>incomplete<inline-formula><graphic/></inline-formula></p></body>')
        data = list(blocks(xml))
        self.assertEqual(len(data), 2)
        self.assertTrue(data[0].startswith("Before ") and data[0].endswith(" after."))
        self.assertIn("(4)", data[1])
        self.assertNotIn("ALTERNATE", "".join(data))
        self.assertNotIn("incomplete", "".join(data))
        for fragment in ('<mfrac><mi>x</mi></mfrac>', '<maction><mi>x</mi></maction>',
                         '<mfrac linethickness="0"><mi>a</mi><mi>b</mi></mfrac>', '<mi href="external">x</mi>',
                         '<mi>\\input</mi>', '<mrow><mi>x</mi>unknown</mrow>'):
            with self.assertRaises(Unsupported):
                formula(ET.fromstring(math(fragment)))
        with self.assertRaises(Unsupported):
            formula(ET.fromstring("<inline-formula>"+m+m+"</inline-formula>"))

    def test_each_formula_is_wholly_inside_a_native_record(self) -> None:
        expression = OPEN + " α + β " * 60 + CLOSE
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.txt"
            for offset in (CHUNK-1, CHUNK-6, CHUNK-20, CHUNK-130, 65530):
                raw = ("a "*(offset//2) + expression + " z"*4000).encode()
                path.write_bytes(raw)
                spec = Source("pmc1",path.name,sha(raw),"train","physics","Study","https://example.org",
                              "CC-BY-4.0","https://example.org/license","Test")
                chunks = list(verified_chunks(path,spec))
                self.assertEqual(sum(expression in piece for piece in chunks), 1)
                self.assertTrue(all(piece.count(OPEN)==piece.count(CLOSE) for piece in chunks))

    def test_equations_retain_identity_licence_and_locked_counts(self) -> None:
        meta=json.dumps(META).encode()
        expr=math('<mi>x</mi><mo>=</mo><mn>1</mn>')
        xml=XML.replace(b'</body>', ('<disp-formula>'+expr+'</disp-formula></body>').encode())
        data,row=extract(ACC,DOI,"physics","train",meta,xml,equations=True)
        self.assertEqual(row["equation_count"], 1)
        self.assertIn((OPEN+"x = 1"+CLOSE).encode(), data)
        with self.assertRaises(ValueError):
            extract(ACC,DOI,"physics","train",meta,XML,equations=True)
        with self.assertRaisesRegex(ValueError, "reserved"):
            extract(ACC,DOI,"physics","train",meta,xml.replace(b"Observation",OPEN.encode()+b"fake"),equations=True)
        with self.assertRaises(ValueError):
            extract(ACC,DOI,"physics","train",json.dumps(META|{"is_retracted": True}).encode(),xml,equations=True)
        with tempfile.TemporaryDirectory() as tmp, patch("datasets.multidisciplinary_papers.prepare.download", side_effect=AssertionError):
            root=Path(tmp)
            (root/(ACC+".xml")).write_bytes(xml)
            (root/(ACC+".json")).write_bytes(meta)
            record=dict(accession=ACC,doi=DOI,discipline="physics",split="train",sha256=sha(data),
                        metadata_sha256=sha(meta),xml_sha256=sha(xml),equation_count=2)
            lock=root/"lock.json"
            lock.write_text(json.dumps({"version":2,"papers":[record]}))
            with self.assertRaisesRegex(ValueError,"equation count"):
                replay(lock,root,root/"bad",True)
            self.assertFalse((root/"bad").exists())
