"""Проверка сохранения ID и сдвига диапазонов при публикации."""

from dataclasses import dataclass
import unittest
from unittest.mock import patch

from patch_preview import PatchError
from version_builder import rebuild_catalog


@dataclass
class Fragment:
    fragment_id: str
    latex: str
    pdf_page: int
    search_text: str
    search_units: list
    aliases: list


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.source = "one\ntwo\n"
        self.entries = [
            {"fragment_id": "a", "start_offset": 0, "end_offset": 4, "latex": "one\n",
             "pdf_page": 1, "search_text": "one", "search_units": [["text", "one"]], "aliases": ["old-a"]},
            {"fragment_id": "b", "start_offset": 4, "end_offset": 8, "latex": "two\n",
             "pdf_page": 1, "search_text": "two", "search_units": [["text", "two"]], "aliases": []},
        ]
        self.edits = [(0, 4, "longer\n", "a", 1)]
        self.candidate = "longer\ntwo\n"

    def test_stable_ids_and_reuse(self):
        def segment(source, **kw):
            self.assertEqual(kw["retained_ids"], {(0, 7): "a", (7, 11): "b"})
            return [Fragment("a", "longer\n", 1, "longer", [["text", "longer"]], []),
                    Fragment("b", "two\n", 1, "unexpected", [["text", "unexpected"]], [])]
        with patch("version_builder.segment_document", segment):
            rows = rebuild_catalog(self.source, self.candidate, self.entries, self.edits, "doc", 2)
        self.assertEqual(rows[0]["aliases"], ["old-a"])
        self.assertEqual(rows[0]["search_text"], "longer")
        self.assertEqual(rows[1]["search_text"], "two")

    def test_reject_structure_change(self):
        with patch("version_builder.segment_document", return_value=[]):
            with self.assertRaises(PatchError):
                rebuild_catalog(self.source, self.candidate, self.entries, self.edits, "doc", 2)


if __name__ == "__main__":
    unittest.main()
