"""Preserve, attribute and validate author-written transitions in the actual training format."""
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from datasets.multidisciplinary_papers import derivations as d
from datasets.multidisciplinary_papers.equations import CLOSE, OPEN
from datasets.multidisciplinary_papers.prepare import extract, replay, sha
from medha_local_llm.science_corpus import CHUNK, Source, verified_chunks
from medha_local_llm.tests.test_multidisciplinary_papers import ACC, DOI, META, XML
from medha_local_llm.tests.test_research_equations import math
from scripts.verify_equation_streams import measure

A, B = OPEN+"x = 2"+CLOSE, OPEN+"y = 4"+CLOSE
BRIDGE = " By substituting the measured value in the second relation we obtain "
MARKED = d.OPEN+A+BRIDGE+B+d.CLOSE


class DerivationTests(unittest.TestCase):
    def test_operation_must_be_prose_between_distinct_equations(self) -> None:
        self.assertEqual(list(d.annotate([A+BRIDGE+B])),[MARKED])
        for text in (A+" and another result "+B,A+BRIDGE+A,A+OPEN+"substituting the number"+CLOSE+B,
                     A+(" words "*150)+BRIDGE+B,A+BRIDGE+OPEN+"4"+CLOSE):
            self.assertEqual(list(d.steps(text)),[])
        self.assertEqual(len(list(d.steps(A+BRIDGE+B+BRIDGE+A))),1)
        for fragments in ([MARKED[:20],MARKED[20:]],[d.OPEN+MARKED+d.CLOSE],[MARKED.replace(B,A)]):
            with self.assertRaises(ValueError):
                d.inventory(fragments)

    def test_sections_unsupported_math_and_figures_interrupt_chains(self) -> None:
        left = "<disp-formula>"+math("<mi>x</mi><mo>=</mo><mn>2</mn>")+"</disp-formula>"
        right = "<disp-formula>"+math("<mi>y</mi><mo>=</mo><mn>4</mn>")+"</disp-formula>"
        before = left+"<p>"+BRIDGE.strip()+"</p>"
        for barrier in ("<fig><p>Caption</p></fig>","<p><inline-formula><graphic/></inline-formula></p>","</sec><sec>"):
            xml=ET.fromstring("<body><sec>"+before+barrier+right+"</sec></body>")
            self.assertEqual(d.inventory(d.blocks(xml))[0],0)
        self.assertEqual(d.inventory(d.blocks(ET.fromstring("<body>"+before+right+"</body>")))[0],1)

    def test_split_boundaries_and_per_article_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"study.txt"
            for offset in (CHUNK-2,CHUNK-12,CHUNK-50,CHUNK-84,65512):
                data = ("x "*(offset//2)+MARKED+" z"*4500).encode()
                path.write_bytes(data)
                spec = Source("pmc1",path.name,sha(data),"train","physics","Study","https://example.org",
                              "CC-BY-4.0","https://example.org/license","Test")
                chunks = list(verified_chunks(path,spec))
                self.assertEqual(sum(MARKED in c for c in chunks),1)
                self.assertEqual(measure(chunks,[d.inventory([MARKED])])["derivations"],1)
                with self.assertRaisesRegex(ValueError,"digest"):
                    measure(chunks,[d.inventory([MARKED.replace("measured","repeated")])])
                for wrong in ([],[d.inventory([MARKED])]*2):
                    with self.assertRaises(ValueError):
                        measure(chunks,wrong)

    def test_source_lock_hash_count_spoof_and_offline_replay(self) -> None:
        a = math("<mi>x</mi><mo>=</mo><mn>2</mn>")
        b = math("<mi>y</mi><mo>=</mo><mn>4</mn>")
        body = ("<disp-formula>"+a+"</disp-formula><p>"+BRIDGE+"</p><disp-formula>"+b+"</disp-formula></body>").encode()
        xml=XML.replace(b"</body>",body)
        meta=json.dumps(META).encode()
        data,row=extract(ACC,DOI,"physics","train",meta,xml,derivations=True)
        self.assertEqual(row["derivation_count"],1)
        self.assertEqual(row["derivation_sha256"],d.inventory([data.decode()])[1])
        with self.assertRaisesRegex(ValueError,"reserved"):
            extract(ACC,DOI,"physics","train",meta,xml.replace(b"Observation",d.OPEN.encode()+b"spoof"),derivations=True)
        with tempfile.TemporaryDirectory() as tmp, patch("datasets.multidisciplinary_papers.prepare.download",side_effect=AssertionError):
            root=Path(tmp)
            (root/(ACC+".xml")).write_bytes(xml)
            (root/(ACC+".json")).write_bytes(meta)
            record=dict(accession=ACC,doi=DOI,discipline="physics",split="train",sha256=sha(data),
                        metadata_sha256=sha(meta),xml_sha256=sha(xml),equation_count=row["equation_count"],
                        math_span_count=row["math_span_count"],derivation_count=1,derivation_sha256=row["derivation_sha256"])
            for i,changes in enumerate(({"derivation_count":2},{"derivation_sha256":"0"*64},{})):
                lock=root/"lock.json"
                lock.write_text(json.dumps({"version":3,"papers":[record|changes]}))
                if changes:
                    with self.assertRaisesRegex(ValueError,"derivation inventory"):
                        replay(lock,root,root/str(i),True)
                else:
                    replay(lock,root,root/str(i),True)
            record.update(title="Different chemical study")
            lock.write_text(json.dumps({"version":3,"papers":[record]}))
            with self.assertRaisesRegex(ValueError,"Changed article title"):
                replay(lock,root,root/"renamed",True)
