import unittest
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import defaultdict

import pymupdf

from pdf_mapping import page_details, build_mapping, instrument, MAPPING_ALGORITHM, outside_signatures, span_text
from verify_mapping import check_outside_lines, check_outside_pixels, verify_preview
from patch_preview import PatchError, build_pdf, apply_patch


def document(text1="first", text2="second", label=True, shift=0):
    d = pymupdf.open()
    p = d.new_page()
    a = d.add_ocg("CRC0000") if label else 0
    b = d.add_ocg("CRC0001") if label else 0
    p.insert_text((50, 50), text1, oc=a)
    p.insert_text((150+shift, 50), text2, oc=b)
    p.insert_text((50, 100), "footer")
    return d


class TaggedTests(unittest.TestCase):
    def setUp(self):
        self.entries = [
            {"fragment_id": "a", "latex": "first"},
            {"fragment_id": "b", "latex": "second"},
        ]
        self.labels = {"CRC0000": "a", "CRC0001": "b"}
        self.pages = defaultdict(set, a={1}, b={1})

    def details(self, original, tagged):
        return page_details(original[0], tagged[0], self.entries,
                            self.labels, self.pages)

    def test_same_line_different_owners(self):
        with document(label=False) as old, document() as tagged:
            m, rows, owners = self.details(old, tagged)
            self.assertEqual(m["a"]["status"], "verified")
            self.assertEqual(m["b"]["status"], "verified")
            self.assertEqual(m["b"]["text"], "second")
            self.assertTrue(any(not v for v in owners))

    def test_different_render_rejected(self):
        with document(label=False) as old, document(shift=3) as tagged:
            self.assertIsNone(self.details(old, tagged))

    def test_outside_change_rejected(self):
        with document(label=False) as old, document() as tagged, \
             document(text2="changed", label=False) as new, document(text2="changed") as new_tagged:
            _, rows, owners = self.details(old, tagged)
            _, new_rows, new_owners = self.details(new, new_tagged)
            with self.assertRaises(PatchError):
                check_outside_lines(rows, owners, new_rows, new_owners, {"a"})

    def test_glyph_coordinate_tolerance(self):
        row = {"text": "a", "font": "F1", "bbox": [10.004, 20, 15, 30],
               "origin": [10.004, 29]}
        shifted = dict(row, bbox=[10.006, 20, 15, 30],
                       origin=[10.006, 29])
        check_outside_lines([row], [{"b"}], [shifted], [{"b"}], {"a"})
        shifted = dict(row, bbox=[10.03, 20, 15, 30],
                       origin=[10.03, 29])
        with self.assertRaises(PatchError):
            check_outside_lines([row], [{"b"}], [shifted], [{"b"}], {"a"})
        with self.assertRaises(PatchError):
            check_outside_lines([row], [{"b"}], [dict(row, font="F2")], [{"b"}], {"a"})
        with self.assertRaises(PatchError):
            check_outside_lines([row, row], [{"b"}, {"b"}], [row], [{"b"}], {"a"})

    def test_glyph_coordinate_matching_is_one_to_one(self):
        def row(x):
            return {"text": "a", "font": "F1", "bbox": [x, 20, x+5, 30],
                    "origin": [x, 29]}
        check_outside_lines([row(10), row(10.025)], [{"b"}, {"b"}],
                            [row(10.015), row(9.99)], [{"b"}, {"b"}], {"a"})
        with self.assertRaises(PatchError):
            check_outside_lines([row(10), row(10.025)], [{"b"}, {"b"}],
                                [row(9.99), row(9.995)], [{"b"}, {"b"}], {"a"})

    def test_external_pixels(self):
        with document(label=False) as old, document(text2="changed", label=False) as new:
            with self.assertRaises(PatchError):
                check_outside_pixels(old[0], new[0], [[40, 30, 90, 60]])

    def test_layer_isolation(self):
        with document() as before, document(text1="changed") as target_changed, \
             document(text2="changed") as outside_changed:
            before_masked = outside_signatures(before, self.labels, {"a"}, {1})
            target_masked = outside_signatures(target_changed, self.labels, {"a"}, {1})
            other_masked = outside_signatures(outside_changed, self.labels, {"a"}, {1})
            self.assertEqual(before_masked, target_masked)
            self.assertNotEqual(before_masked, other_masked)

    def test_layer_isolation_catches_graphics(self):
        with document() as before, document() as after:
            after[0].draw_rect(pymupdf.Rect(50, 120, 80, 130), color=(1, 0, 0))
            a = outside_signatures(before, self.labels, {"a"}, {1})
            b = outside_signatures(after, self.labels, {"a"}, {1})
            self.assertNotEqual(a, b)

    def test_multpage_fragment_not_verified(self):
        self.pages["a"].add(2)
        with document(label=False) as old, document() as tagged:
            m, _, _ = self.details(old, tagged)
            self.assertEqual(m["a"]["status"], "unverified")


class MappingPipelineTests(unittest.TestCase):
    def test_no_alternative_mapping(self):
        with patch("pdf_mapping.tagged_pages", return_value={}):
            m = build_mapping("missing.pdf", [{"fragment_id": "a", "pdf_page": 1}])
        self.assertEqual(m["a"]["status"], "unverified")
        self.assertEqual(m["a"]["method"], MAPPING_ALGORITHM)
        self.assertEqual(m["a"]["rects"], [])

    def test_implicit_word_space(self):
        span = {"dir": (1, 0), "spacewidth": 3, "chars": [
            (ord("a"), 1, (10, 20), (10, 10, 15, 22)),
            (ord("b"), 2, (15, 20), (15, 10, 20, 22)),
            (ord("c"), 3, (23, 20), (23, 10, 28, 22)),
        ]}
        self.assertEqual(span_text(span), "ab c")

    def test_native_latex(self):
        if not shutil.which("latexmk") or not shutil.which("kpsewhich"):
            self.skipTest("TeX unavailable")
        fmt = subprocess.run(["kpsewhich", "-engine=pdftex", "-format=fmt", "pdflatex.fmt"],
                             capture_output=True, text=True)
        if fmt.returncode != 0:
            self.skipTest("pdflatex format unavailable")
        source = ("\\documentclass{article}\n\\begin{document}\n"
                  "\\noindent First fragment.\\par\n"
                  "\\noindent Second fragment.\\par\n"
                  "\\end{document}\n")
        entries = []
        for fid, text in [("a", "\\noindent First fragment.\\par\n"),
                          ("b", "\\noindent Second fragment.\\par\n")]:
            start = source.index(text)
            entries.append({"fragment_id": fid, "latex": text, "pdf_page": 1,
                            "start_offset": start, "end_offset": start + len(text)})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path, _ = build_pdf(source, folder / "before", 15)
            result = build_mapping(path, entries)
            blocks = [{"fragment_id": "a",
                       "new_text": "\\noindent Fixed fragment.\\par\n"}]
            modified, _ = apply_patch(source, {x["fragment_id"]: x for x in entries},
                                      ["a"], blocks)
            build_pdf(modified, folder / "after", 15)
            checked = verify_preview(source, entries, ["a"], blocks, folder, result)
            self.assertEqual(checked["status"], "block_preview_verified")
        self.assertEqual(result["a"]["status"], "verified")
        self.assertEqual(result["b"]["status"], "verified")
        self.assertIn("First fragment.", result["a"]["text"])
        self.assertIn("Second fragment.", result["b"]["text"])


if __name__ == "__main__":
    unittest.main()
