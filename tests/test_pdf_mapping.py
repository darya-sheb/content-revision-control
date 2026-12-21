"""Проверки консервативной привязки и ограничения области PDF."""

import unittest

import pymupdf

from patch_preview import PatchError
from pdf_mapping import map_page
from verify_mapping import check_outside_lines, check_outside_pixels


def item(fid, x, y):
    return {"fragment_id": fid, "latex": rf"\PdfAt{{{x}}}{{{y}}}{{text}}", "pdf_page": 1}


def line(text, x0, y):
    return {"text": text, "bbox": [x0, y - 8, x0 + 40, y + 2], "baselines": [y]}


class MappingTests(unittest.TestCase):
    def test_unique_anchors(self):
        entries = [item("a", 10, 20), item("b", 10, 40)]
        mapping, _, _ = map_page(None, 1, entries, [line("first", 10, 20), line("second", 10, 40)])
        self.assertEqual(mapping["a"]["status"], "verified")
        self.assertEqual(mapping["b"]["text"], "second")

    def test_ambiguous_line(self):
        entries = [item("a", 10, 20), item("b", 25, 20)]
        mapping, _, _ = map_page(None, 1, entries, [line("same line", 10, 20)])
        self.assertEqual(mapping["a"]["status"], "unverified")
        self.assertEqual(mapping["b"]["status"], "unverified")

    def test_missing_anchor(self):
        mapping, _, _ = map_page(None, 1, [item("a", 10, 80)], [line("other", 10, 20)])
        self.assertEqual(mapping["a"]["status"], "unverified")

    def test_external_text_change(self):
        old = [line("old", 10, 20), line("untouched", 10, 40)]
        new = [line("new", 10, 20), line("changed!", 10, 40)]
        owners = [{"a"}, {"b"}]
        with self.assertRaises(PatchError):
            check_outside_lines(old, owners, new, owners, {"a"})

    def test_external_pixels(self):
        with pymupdf.open() as old, pymupdf.open() as new:
            a, b = old.new_page(), new.new_page()
            a.insert_text((50, 50), "old")
            b.insert_text((50, 50), "new")
            self.assertTrue(check_outside_pixels(a, b, [[40, 30, 90, 60]]))
            with self.assertRaises(PatchError):
                check_outside_pixels(a, b, [[100, 100, 150, 150]])


if __name__ == "__main__":
    unittest.main()
