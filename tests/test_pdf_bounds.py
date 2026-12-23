import unittest

import pymupdf

from patch_preview import PatchError
from verify_mapping import check_page_bounds


def document(entries, rotation=0):
    d = pymupdf.open()
    p = d.new_page(width=100, height=80)
    for point, value in entries:
        p.insert_text(point, value, fontsize=12)
    p.set_rotation(rotation)
    return d


class PageBoundsTests(unittest.TestCase):
    def check(self, before, after, reject=False, rotation=0):
        with document(before, rotation) as a, document(after, rotation) as b:
            if reject:
                with self.assertRaisesRegex(PatchError, "за границу"):
                    check_page_bounds(a[0], b[0])
            else:
                check_page_bounds(a[0], b[0])

    def test_normal_text(self):
        self.check([((10, 20), "A")], [((10, 20), "B")])

    def test_partial_glyph(self):
        self.check([], [((96, 20), "A")], reject=True)

    def test_fully_outside(self):
        self.check([], [((110, 20), "A")], reject=True)

    def test_bottom_overflow(self):
        self.check([], [((10, 79), "A")], reject=True)

    def test_preserves_preexisting_overflow(self):
        self.check([((96, 20), "A")], [((96, 20), "A"), ((10, 20), "B")])

    def test_removes_preexisting_overflow(self):
        self.check([((96, 20), "A")], [((10, 20), "A")])

    def test_rejects_duplicate_overflow(self):
        self.check([((96, 20), "A")], [((96, 20), "A"), ((96, 20), "A")], reject=True)

    def test_rotated_page(self):
        self.check([], [((85, 30), "A")], rotation=90)
        self.check([], [((96, 30), "A")], reject=True, rotation=90)


if __name__ == "__main__":
    unittest.main()
