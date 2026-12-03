"""Chemistry rights, mathematical boundaries and frozen tokenizer regressions."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.chemistry_papers import arxiv
from medha_local_llm.prepare_1b import prepare
from medha_local_llm.tests.test_pretrain_1b import row
from scripts.prepare_chemistry_delta import LOCKS


class ChemistryDeltaTests(unittest.TestCase):
    def test_replay_rejects_licence_drift_tampering_and_cross_boundary_steps(self):
        text = "## Theory\n\n$x=2$. By substituting this value we obtain $y=4$."
        key = "2401.12345"
        pin = dict(arxiv_id=key, split="train", source_url="https://arxiv.org/abs/"+key, license_url=arxiv.LICENSE,
                   title="Analytical model", authors="A. Author", text_sha256=arxiv.sha(text.encode()),
                   shard="00000_arxiv-papers.jsonl.gz")
        article = dict(id=key, text=text, source="arxiv-papers",
                       metadata={"license":"Creative Commons - Attribution - "+arxiv.LICENSE})
        data, spec = arxiv.extract(article,pin)
        self.assertEqual(spec["derivation_count"],1)
        with self.assertRaises(ValueError):
            arxiv.extract(article | {"metadata":dict(article["metadata"],publisher_license="CC-BY-SA-4.0")},pin)
        for barrier in ("## Discussion", "Figure 1. External image", "$unclosed", r"\begin{table}"):
            other = text.replace(" By", "\n\n"+barrier+"\n\nBy")
            with self.assertRaisesRegex(ValueError,"No intact"):
                arxiv.extract(dict(article,text=other),dict(pin,text_sha256=arxiv.sha(other.encode())))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with gzip.open(root/pin["shard"],"wt") as f:
                f.write(json.dumps(article)+"\n")
            pin.update({k:spec[k] for k in ("sha256","equation_count","math_span_count","derivation_count","derivation_sha256")})
            lock = root/"lock.json"
            lock.write_text(json.dumps({"version":1,"papers":[pin]}))
            arxiv.replay(lock,root,root/"ok")
            self.assertEqual((root/"ok"/spec["path"]).read_bytes(),data)
            lock.write_text(json.dumps({"version":1,"papers":[pin | {"derivation_sha256":"0"*64}]}))
            with self.assertRaises(ValueError):
                arxiv.replay(lock,root,root/"bad")
            self.assertFalse((root/"bad").exists())

    def test_sources_are_new_and_kept_on_one_split(self):
        older = [*LOCKS.parent.glob("multidisciplinary_papers/*.lock.json"),
                 LOCKS.parent/"scientific_papers/sources.lock.json"]
        known = set()
        titles = set()
        for lock in older:
            for paper in json.loads(lock.read_bytes())["papers"]:
                known.add(paper.get("doi") or "10.5194/"+paper.get("id",""))
                known.add(paper.get("accession","").split(".")[0])
                known.add(paper["sha256"])
                if paper.get("title"):
                    titles.add(" ".join(paper["title"].casefold().split()))
        for lock in [LOCKS/"arxiv.lock.json", LOCKS/"pmc.lock.json"]:
            for paper in json.loads(lock.read_bytes())["papers"]:
                identity = paper.get("arxiv_id") or paper["accession"].split(".")[0]
                keys = {identity,paper["sha256"]}
                if paper.get("doi"):
                    keys.add(paper["doi"])
                self.assertTrue(known.isdisjoint(keys),identity)
                known.update(keys)
                title = " ".join(paper["title"].casefold().split())
                self.assertNotIn(title,titles)
                titles.add(title)
                self.assertGreaterEqual(paper["derivation_count"],1)

    def test_frozen_token_ids_and_exact_file_hash_survive_new_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"data.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in [
                row("t","train","molecular thermodynamics "*20), row("v","validation","a different sequence")]))
            a,b = root/"first",root/"frozen"
            before = prepare(src,a,270,1024)
            with patch("medha_local_llm.prepare_1b.learn_bpe",side_effect=AssertionError):
                after = prepare(src,b,270,1,tokenizer_path=a/"tokenizer.json")
                self.assertEqual(before,after)
                for f in ["tokenizer.json","train.bin","validation.bin"]:
                    self.assertEqual((a/f).read_bytes(),(b/f).read_bytes())
                with self.assertRaisesRegex(ValueError,"vocabulary"):
                    prepare(src,root/"wrong",271,1,tokenizer_path=a/"tokenizer.json")
