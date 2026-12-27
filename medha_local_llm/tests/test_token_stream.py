"""Use genuine i16le fixtures independently of the default output format."""
from __future__ import annotations

import hashlib
import io
import json
import stat
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from medha_local_llm import token_stream as streams
except ModuleNotFoundError:  # Support unittest discovery from medha_local_llm/.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm import token_stream as streams

from medha_local_llm.prepare_1b import prepare
from medha_local_llm.tokenizer import ByteBPETokenizer


class TokenStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source, self.out = self.root / "v1", self.root / "v2"
        self.source.mkdir()
        self.manifest_file = self.source / "manifest.json"
        self.tokenizer_file = self.source / "tokenizer.json"
        # The original tokenizer version has 256 bytes followed by six controls.
        self.tokenizer_file.write_bytes(b'{"version": 1, "merges": []}\n')
        self.manifest = {
            "format": streams.V1, "vocab_size": 262,
            "tokenizer_sha256": hashlib.sha256(self.tokenizer_file.read_bytes()).hexdigest(),
            "splits": {}, "provenance": {"edition": 2},
        }
        for split in ("train", "validation"):
            self._write_stream(split, [257, 65, 66, 258, 257, 67, 258], docs=2)

    def _save_manifest(self) -> None:
        self.manifest_file.write_bytes(json.dumps(self.manifest).encode())

    def _write_stream(self, split: str, ids: list[int], docs: int = 1) -> None:
        code = "h" if self.manifest["format"] == streams.V1 else "i"
        raw = struct.pack(f"<{len(ids)}{code}", *ids)
        (self.source / f"{split}.bin").write_bytes(raw)
        self.manifest["splits"][split] = {
            "tokens": len(ids), "documents": docs, "document_sources": {"fixture": docs},
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        self._save_manifest()

    def test_storage_width_range_and_endian(self) -> None:
        self.assertEqual(streams.encode_ids([32_767], 32_768, format_name=streams.V1), b"\xff\x7f")
        values = [0, 32_767, 32_768, 65_535, 65_536, 131_071]
        self.assertEqual(streams.encode_ids(iter(values), 131_072), struct.pack("<6i", *values))
        for invalid in (-1, True, 1.0, 131_072):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                streams.encode_ids([invalid], 131_072)
        for version, size in ((streams.V1, 32_769), (streams.V2, 131_073), ("bogus", 10)):
            with self.subTest(version=version), self.assertRaises(ValueError):
                streams.encode_ids([0], size, format_name=version)

    def test_migrate_exactly_preserves_source_ids_tokenizer_and_provenance(self) -> None:
        original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        # Small blocks force document bodies and adjacent EOS/BOS across reads.
        with patch.object(streams, "_CHUNK_BYTES", 4):
            migrated = streams.migrate(self.source, self.out)
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.source.iterdir()})
        self.assertEqual((self.out / "tokenizer.json").read_bytes(), original["tokenizer.json"])
        self.assertEqual(migrated["format"], streams.V2)
        self.assertEqual(migrated["provenance"], self.manifest["provenance"])
        digest = hashlib.sha256(original["manifest.json"]).hexdigest()
        self.assertEqual(migrated["migrated_from_manifest_sha256"], digest)
        self.assertEqual(streams.validate_corpus(self.source)[2], digest)
        _, result, new_digest = streams.validate_corpus(self.out)
        self.assertNotEqual(new_digest, digest)
        self.assertEqual(result, migrated)
        for split in ("train", "validation"):
            self.assertEqual(result["splits"][split]["document_sources"], {"fixture": 2})
            expected = struct.unpack("<7h", original[f"{split}.bin"])
            self.assertEqual(struct.unpack("<7i", (self.out / f"{split}.bin").read_bytes()), expected)
        with self.assertRaisesRegex(ValueError, "v1"):
            streams.migrate(self.out, self.root / "again")

    def test_prepare_legacy_then_migrate_matches_direct_v2(self) -> None:
        source = self.root / "records.jsonl"
        records = [
            {"schema_version": "1.0.0", "dataset_split": split, "record_id": split,
             "text": (split + " stress strain engineering ") * 20,
             "provenance": {"underlying_license": "fixture", "source_dataset": "fixture",
                            "usage_status": "approved"}}
            for split in ("train", "validation")
        ]
        source.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in records))
        old, current = self.root / "legacy", self.root / "current"
        self.assertEqual(prepare(source, old, 270, 4096, tokenizer_version=1, stream_format=streams.V1)["format"], streams.V1)
        self.assertEqual(prepare(source, current, 270, 4096, tokenizer_version=1)["format"], streams.V2)
        with patch.object(sys, "argv", ["token_stream", "--input", str(old), "--out", str(self.out)]), \
                redirect_stdout(io.StringIO()) as report:
            streams.main()
        self.assertEqual(json.loads(report.getvalue()), streams.validate_corpus(self.out)[1])
        for name in ("tokenizer.json", "train.bin", "validation.bin"):
            self.assertEqual((current / name).read_bytes(), (self.out / name).read_bytes())

    def test_same_batches_come_from_v1_and_migrated_mmaps(self) -> None:
        import torch

        from medha_local_llm.pretrain_1b import batch, load_dataset

        streams.migrate(self.source, self.out)
        _, old, _ = load_dataset(self.source, 4)
        _, new, _ = load_dataset(self.out, 4)
        self.assertEqual(old["train"].dtype, torch.int16)
        self.assertEqual(new["train"].dtype, torch.int32)
        for split in ("train", "validation"):
            x1, y1 = batch(old[split], 4, 3, torch.Generator().manual_seed(7), torch.device("cpu"))
            x2, y2 = batch(new[split], 4, 3, torch.Generator().manual_seed(7), torch.device("cpu"))
            self.assertTrue(torch.equal(x1, x2))
            self.assertTrue(torch.equal(y1, y2))

    def test_i32_mmap_preserves_high_ids(self) -> None:
        from medha_local_llm.pretrain_1b import load_dataset
        # A simple acyclic synthetic merge table reaches the 128K boundary.
        merges = [divmod(i, 256) for i in range(131_072 - 262)]
        tok = ByteBPETokenizer(merges, version=1)
        self.tokenizer_file.write_bytes(json.dumps(tok.state()).encode())
        self.manifest.update(format=streams.V2, vocab_size=tok.vocab_size,
                             tokenizer_sha256=hashlib.sha256(self.tokenizer_file.read_bytes()).hexdigest())
        ids = [tok.bos_token_id, 32_768, 65_536, 131_065, tok.eos_token_id]
        for split in ("train", "validation"):
            self._write_stream(split, ids)
        _, data, _ = load_dataset(self.source, 4)
        self.assertEqual(data["train"].tolist(), ids)
        self.assertEqual(data["validation"].element_size(), 4)

    def test_rejects_corrupt_hashes_and_preserves_output_on_failure(self) -> None:
        path = self.source / "validation.bin"
        values = path.read_bytes()
        path.write_bytes(b"\0\0" + values[2:])
        with self.assertRaisesRegex(ValueError, "token digest"):
            streams.migrate(self.source, self.out)
        self.assertFalse(self.out.exists())
        path.write_bytes(values)
        self.tokenizer_file.write_bytes(self.tokenizer_file.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Tokenizer digest"):
            streams.validate_corpus(self.source)

    def test_rejects_bad_ids_and_frames_with_recomputed_checksums(self) -> None:
        for ids in ([257, -1, 258], [257, 262, 258], [257, 261, 258], [257, 256, 258],
                    [257, 257, 258], [65, 66, 258], [257, 65, 66], [257, 258, 257, 258],
                    [257, 65, 258, 257, 66, 258]):
            self._write_stream("train", ids)
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "document"):
                streams.migrate(self.source, self.out)
            self.assertFalse(self.out.exists())

    def test_invalid_manifests_are_never_mapped(self) -> None:
        for update in ({"format": "wrong"}, {"format": streams.V2}, {"vocab_size": 32769},
                       {"vocab_size": 269}, {"splits": []}, {"splits": {"train": {}}}):
            self.manifest_file.write_bytes(json.dumps({**self.manifest, **update}).encode())
            with self.subTest(update=update), self.assertRaises(ValueError):
                streams.validate_corpus(self.source, verify_token_files=False)
        self._save_manifest()
        with self.assertRaisesRegex(ValueError, "too short"):
            streams.validate_corpus(self.source, sequence=7)
        with self.assertRaises(ValueError):
            streams.validate_corpus(self.source, verify_token_files=None)
        self.manifest_file.write_bytes(b'{"format":"one","format":"two"}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            streams.validate_corpus(self.source)

        self.manifest_file.write_bytes(b'{"count":NaN}')
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            streams.validate_corpus(self.source)

    def test_rejects_missing_and_inconsistent_counts(self) -> None:
        for key, bad in (("tokens", True), ("tokens", 8), ("documents", 1),
                         ("document_sources", {"fixture": True}), ("document_sources", None)):
            spec = self.manifest["splits"]["train"]
            original = spec[key]
            spec[key] = bad
            self._save_manifest()
            with self.subTest(key=key), self.assertRaises(ValueError):
                streams.validate_corpus(self.source)
            spec[key] = original

    def test_destination_must_be_new_and_outside_input(self) -> None:
        self.out.mkdir()
        marker = self.out / "untouched"
        marker.write_bytes(b"test")
        for out in (self.out, self.source, self.source / "new" / "nested"):
            with self.subTest(out=out), self.assertRaises(ValueError):
                streams.migrate(self.source, out)
        self.assertEqual(marker.read_bytes(), b"test")
        self.assertFalse((self.source / "new").exists())
        with patch.object(sys, "argv", ["token_stream", "--input", str(self.source), "--out", str(self.out)]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
            streams.main()
        self.assertEqual(failure.exception.code, 2)

    def test_junctions_and_symlinks_are_rejected_even_without_link_creation_privileges(self) -> None:
        # CI and some Windows hosts cannot create real directory junctions.
        lstat = Path.lstat
        for index, (mode, attributes) in enumerate(((stat.S_IFLNK, 0), (stat.S_IFDIR, 0x400))):
            def simulated_stat(path: Path) -> object:
                if path == self.source:
                    return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
                return lstat(path)

            with self.subTest(index=index), patch.object(Path, "lstat", simulated_stat):
                with self.assertRaisesRegex(ValueError, "non-symlink"):
                    streams.validate_corpus(self.source)

    def test_rejects_symlinked_stream_or_destination(self) -> None:
        stream = self.source / "train.bin"
        original = self.root / "original"
        stream.rename(original)
        try:
            stream.symlink_to(original)
            self.out.symlink_to(self.root / "new")
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks unavailable on this host")
        with self.assertRaisesRegex(ValueError, "non-symlink"):
            streams.validate_corpus(self.source)
        with self.assertRaisesRegex(ValueError, "non-symlink"):
            streams.migrate(self.source, self.out)
