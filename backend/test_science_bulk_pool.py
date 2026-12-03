import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.science_pool_v2 import collect, qm9, release


class ScientificSourcePool(unittest.TestCase):
    def test_pinned_training_split_and_credits(self):
        rows=collect.simulations()
        self.assertGreaterEqual(sum(r["bytes"] for r in rows),10**12)
        self.assertEqual(len({r["path"] for r in rows}),len(rows))
        for r in rows:
            self.assertEqual(r["split"],"train")
            self.assertIn("/data/train/",r["url"])
        lock=json.loads((collect.HERE/"simulations.lock.json").read_bytes())
        for s in lock["datasets"]:
            self.assertEqual(collect.digest(collect.HERE/s["attribution"]),s["card_sha256"])
        self.assertEqual(collect.select(rows,None,10),[])
        self.assertEqual(collect.select(rows,1,None),rows[:1])

    def test_corruption_and_partial_download_never_publish_a_file(self):
        data=collect.HDF5_MAGIC+b"fixture"
        good=dict(path="safe/train/test.hdf5",url="https://example.org/fixture",bytes=len(data),
                  sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for payload in (b"<html/ >",data[:-1],data+b"x",data[:-1]+b"x"):
                with patch("urllib.request.urlopen",return_value=io.BytesIO(payload)),self.assertRaises(ValueError):
                    collect.fetch(root,good)
                self.assertFalse((root/good["path"]).exists())
            with patch("urllib.request.urlopen",return_value=io.BytesIO(data)):
                target=collect.fetch(root,good)
            with patch("urllib.request.urlopen",side_effect=AssertionError):
                self.assertEqual(collect.fetch(root,good),target)
                target.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    collect.fetch(root,good)
                with self.assertRaises(ValueError):
                    collect.fetch(root,dict(good,path="../escape"))

    def test_release_replay_requires_all_parts_and_matching_server_digests(self):
        data=b"0123456789abcd"
        row=dict(dataset="fixture",file="a.hdf5",path="a.hdf5",bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as tmp,patch.object(release,"PART_BYTES",6):
            root=Path(tmp)
            local=root/"input"
            local.write_bytes(data)
            contents={}
            assets={}
            def attach(path,sha,size,listing):
                contents[path.name]=path.read_bytes()
                self.assertEqual(hashlib.sha256(contents[path.name]).hexdigest(),sha)
                listing[path.name]={"state":"uploaded","digest":"sha256:"+sha,"size":size}
            with patch.object(release,"attach",side_effect=attach):
                release.upload(row,local,root,assets)
            receipt=json.loads(contents["source-"+row["sha256"]+".json"])
            self.assertTrue(release.complete(row,receipt,assets))
            self.assertEqual(b"".join(contents[p["name"]] for p in receipt["parts"]),data)
            name=receipt["parts"][1]["name"]
            assets[name]["digest"]="sha256:"+"f"*64
            self.assertFalse(release.complete(row,receipt,assets))
            del assets[name]
            self.assertFalse(release.complete(row,receipt,assets))
            self.assertFalse(release.complete(row,dict(receipt,parts=receipt["parts"][:1]),assets))

    def test_molecule_values_are_finite_and_atom_labels_are_preserved(self):
        sample="3\ngdb 4 "+" ".join(["1"]*15)+"\nO 0 0 0 -0.8\nH 1 0 0 0.4\nH 0 1 0 0.4\n1 2 3\nO O\nInChI=1S/H2O\n"
        self.assertEqual(qm9.properties(sample,4)[:3],[4,"H2O",3])
        with self.assertRaises(ValueError):
            qm9.properties(sample.replace("-0.8","NaN"),4)
        with self.assertRaises(ValueError):
            qm9.properties(sample,5)
