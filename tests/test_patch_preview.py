"""Проверки подстановки и сравнения PDF без внешнего API и LaTeX."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import fitz

from patch_preview import PatchError, apply_patch, compare_pdfs


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.source = "head\nfirst%\nsecond\ntail\n"
        self.entries = {
            "a": {"start_offset": 5, "end_offset": 12, "latex": "first%\n", "pdf_page": 1},
            "b": {"start_offset": 12, "end_offset": 19, "latex": "second\n", "pdf_page": 1},
        }

    def test_preserves_newline(self):
        result, _ = apply_patch(self.source, self.entries, ["a"], [
            {"fragment_id": "a", "new_text": "changed%"}
        ])
        self.assertEqual(result, "head\nchanged%\nsecond\ntail\n")

    def test_multiple_replacements(self):
        result, _ = apply_patch(self.source, self.entries, ["a", "b"], [
            {"fragment_id": "a", "new_text": "longer first"},
            {"fragment_id": "b", "new_text": "new second"}
        ])
        self.assertEqual(result, "head\nlonger first\nnew second\ntail\n")

    def test_rejects_outside_target(self):
        with self.assertRaises(PatchError):
            apply_patch(self.source, self.entries, ["a"], [{"fragment_id": "b", "new_text": "bad"}])

    def test_rejects_duplicate(self):
        with self.assertRaises(PatchError):
            apply_patch(self.source, self.entries, ["a"], [
                {"fragment_id": "a", "new_text": "one"},
                {"fragment_id": "a", "new_text": "two"}
            ])

    def test_rejects_stale_source(self):
        with self.assertRaises(PatchError):
            apply_patch(self.source.replace("first", "other"), self.entries, ["a"],
                        [{"fragment_id": "a", "new_text": "changed"}])

    def test_rejects_unsafe_command(self):
        with self.assertRaises(PatchError):
            apply_patch(self.source, self.entries, ["a"],
                        [{"fragment_id": "a", "new_text": r"\input{another-file}"}])


def pdf(path, texts):
    with fitz.open() as doc:
        for value in texts:
            page = doc.new_page()
            page.insert_textbox(fitz.Rect(30, 30, 550, 800), value, fontsize=10)
        doc.save(path)


class PDFTests(unittest.TestCase):
    def compare(self, old, new, pages):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            pdf(directory / "before.pdf", old)
            pdf(directory / "after.pdf", new)
            result = compare_pdfs(directory / "before.pdf", directory / "after.pdf", pages, directory)
            if result["changed_pages"]:
                page = result["changed_pages"][0]
                self.assertTrue((directory / f"before-page-{page:03d}.png").exists())
            return result

    def test_visible_change(self):
        result = self.compare(["x=1", "same"], ["x=2", "same"], {1})
        self.assertEqual(result["changed_pages"], [1])
        self.assertEqual(result["page_text_growth"], 0)
        self.assertFalse(result["block_mapping_verified"])

    def test_outside_page(self):
        with self.assertRaises(PatchError):
            self.compare(["x=1", "same"], ["x=2", "changed"], {1})

    def test_large_growth(self):
        with self.assertRaises(PatchError):
            self.compare(["x=1"], ["x=2 " + "word " * 100], {1})

    def test_no_visible_change(self):
        with self.assertRaises(PatchError):
            self.compare(["same"], ["same"], {1})

    def test_page_count(self):
        with self.assertRaises(PatchError):
            self.compare(["old"], ["new", "extra"], {1})


if __name__ == "__main__":
    unittest.main()
