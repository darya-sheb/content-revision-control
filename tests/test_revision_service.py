"""Тесты соединения оркестратора с проверкой патча без модели и компилятора."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest

from patch_preview import PatchError
from revision_service import finish_revision, verify_selection


class ServiceTests(unittest.TestCase):
    def setup_record(self, outcome="proposed_patch"):
        return {
            "technical_status": "ok",
            "answer": {"outcome": outcome, "patch": {"blocks": [{"fragment_id": "a", "new_text": "new"}]}},
            "request": {"input": json.dumps({"document_id": "doc", "document_version": 1,
                                            "target_fragment_ids": ["a"],
                                            "targets": [{"fragment_id": "a", "latex": "old"}]})},
        }

    def run_service(self, record, prepare, verify, deadline=None):
        with TemporaryDirectory() as tmp:
            finish_revision(record, "old", [{"fragment_id": "a"}],
                            [{"fragment_id": "a", "latex": "old"}], ("doc", 1),
                            {"a": {"status": "verified"}}, tmp, tmp,
                            deadline if deadline is not None else monotonic() + 120,
                            prepare=prepare, verify=verify)

    def test_success(self):
        def prepare(*args, **kwargs):
            folder = args[-1]
            folder.mkdir()
            self.assertEqual(Path(kwargs["baseline_dir"]), folder.parent)
            return {"status": "preview_ready"}
        record = self.setup_record()
        self.run_service(record, prepare, lambda *a: {
            "status": "block_preview_verified", "block_mapping_verified": True
        })
        self.assertEqual(record["review_status"], "verified_preview")
        self.assertFalse(record["approval_available"])

    def test_failure_hides_patch(self):
        record = self.setup_record()
        self.run_service(record, lambda *a, **kw: {"status": "rejected", "error": "bad"}, None)
        self.assertEqual(record["answer"]["outcome"], "needs_human_decision")
        self.assertIsNone(record["answer"]["patch"])
        self.assertEqual(record["model_answer"]["outcome"], "proposed_patch")

    def test_no_change(self):
        record = self.setup_record("no_change")
        self.run_service(record, None, None)
        self.assertEqual(record["review_status"], "not_required")

    def test_deadline(self):
        record = self.setup_record()
        self.run_service(record, None, None, deadline=monotonic())
        self.assertEqual(record["review_status"], "rejected")

    def test_unverified_selection(self):
        with self.assertRaises(PatchError):
            verify_selection(["a"], {"a": {"status": "unverified"}})


if __name__ == "__main__":
    unittest.main()
