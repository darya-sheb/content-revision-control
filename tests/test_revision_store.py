"""Проверки неизменяемых артефактов без PostgreSQL."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patch_preview import PatchError, digest
from revision_store import copy_immutable, checked_artifacts, file_hash


class StorageTests(unittest.TestCase):
    def test_copy_idempotent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.write_text("one")
            destination = root / "stored"
            for _ in range(2):
                copy_immutable(destination, {"document.tex": src})
            self.assertEqual((destination / "document.tex").read_text(), "one")
            src.write_text("two")
            with self.assertRaises(PatchError):
                copy_immutable(destination, {"document.tex": src})
            self.assertEqual((destination / "document.tex").read_text(), "one")

    def test_verified_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preview = root / "preview"
            after = preview / "after"
            after.mkdir(parents=True)
            source = "old\n"
            (after / "document.tex").write_text("new\n")
            (after / "document.pdf").write_bytes(b"test pdf bytes")
            (after / "document.synctex.gz").write_bytes(b"test synctex")
            (preview / "patch.diff").write_text("diff")
            (preview / "validation.json").write_text("{}")
            report = {"status": "block_preview_verified", "block_mapping_verified": True,
                      "block_text_growth": 0, "base_sha256": digest(source),
                      "candidate_sha256": digest("new\n"),
                      "pdf_sha256": {"after": file_hash(after / "document.pdf")}}
            (preview / "block-validation.json").write_text(json.dumps(report))
            record = {"answer": {"patch": {"blocks": [{"fragment_id": "a", "new_text": "new"}]}},
                      "block_validation": report}
            result = root / "result.json"
            result.write_text(json.dumps(record))
            catalog = [{"fragment_id": "a", "latex": source, "start_offset": 0,
                        "end_offset": len(source), "pdf_page": 1}]
            files, tex_hash, pdf_hash = checked_artifacts(record, source, catalog, ["a"], result)
            self.assertEqual(tex_hash, digest("new\n"))
            self.assertEqual(pdf_hash, report["pdf_sha256"]["after"])
            self.assertIn("patch.diff", files)
            (after / "document.pdf").write_bytes(b"changed bytes")
            with self.assertRaises(PatchError):
                checked_artifacts(record, source, catalog, ["a"], result)


if __name__ == "__main__":
    unittest.main()
