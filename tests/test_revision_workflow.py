"""Тесты ветвлений оркестратора без БД и платных запросов."""

from contextlib import nullcontext
import json
from pathlib import Path
from time import monotonic
import unittest

from context_retrieval import explicit_links
from revision_workflow import run_revision


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "prompts/revision_v2.json").read_text(encoding="utf-8"))
SCOPE = ("test", 1)
TARGETS = [{"fragment_id": "target", "latex": "$x=1$", "order": 0}]
CONTEXT = [{"fragment_id": "neighbor", "document_version": 1, "kind": "neighbor",
            "context_latex": "$y=2$"}]


class Connection:
    def transaction(self):
        return nullcontext()


class Tokenizer:
    def encode_ordinary(self, text):
        return text.split()


def answer(outcome, **kw):
    result = {"outcome": outcome, "reason_code": "defect_not_found",
              "explanation": "Проверено.", "patch": None,
              "sources": [{"fragment_id": "target", "document_version": 1}],
              "next_action": None, "corpus_queries": []}
    result.update(kw)
    return result


def response(value):
    return {"model": "mistral-5-flash", "status": "completed",
            "usage": {"input_tokens": 2000, "output_tokens": 700},
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": json.dumps(value) if not isinstance(value, str) else value}
            ]}]}


class WorkflowTests(unittest.TestCase):
    def run_flow(self, answers, search=None):
        calls = []
        record = {}
        def model(payload, key, timeout):
            calls.append(payload)
            return response(answers[len(calls) - 1])
        def lookup(*args):
            if search is None:
                raise AssertionError("Неожиданный допоиск")
            return search(*args)
        result = run_revision(
            CONFIG, Connection(), SCOPE, "test.tex", [], TARGETS,
            "Проверьте.", CONTEXT, None, "mock", monotonic() + 120,
            record, lambda: None, model_call=model, followup_search=lookup,
            tokenizer=Tokenizer(),
        )
        return result, record, calls

    def test_single_call(self):
        result, record, calls = self.run_flow([answer("no_change")])
        self.assertEqual(result["outcome"], "no_change")
        self.assertEqual(len(calls), 1)

    def test_followup(self):
        requested = answer("request_context", reason_code=None, corpus_queries=["определение"])
        def search(conn, scope, source, catalog, queries, excluded, encoder, deadline):
            self.assertEqual(queries, ["определение"])
            self.assertEqual(set(excluded), {"target", "neighbor"})
            return [{"fragment_id": "new", "document_version": 1, "kind": "followup",
                     "context_latex": "Определение"}], False
        final = answer("no_change", sources=[
            {"fragment_id": "target", "document_version": 1},
            {"fragment_id": "new", "document_version": 1}])
        result, record, calls = self.run_flow([requested, final], search)
        self.assertEqual(result["outcome"], "no_change")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["max_output_tokens"], 4300)
        self.assertNotIn("request_context", calls[1]["text"]["format"]["schema"]["properties"]["outcome"]["enum"])
        self.assertEqual(json.loads(calls[1]["input"])["retry"]["status"], "ok")

    def test_invalid_format_retry(self):
        result, record, calls = self.run_flow(["not json", answer("no_change")])
        self.assertEqual(result["outcome"], "no_change")
        self.assertEqual(json.loads(calls[1]["input"])["retry"]["kind"], "format_error")

    def test_no_third_call(self):
        result, record, calls = self.run_flow(["not json", "also invalid"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["outcome"], "needs_human_decision")
        self.assertIsNone(result["patch"])
        self.assertEqual(record["technical_status"], "invalid_response")

    def test_search_timeout(self):
        def lookup(*args):
            raise TimeoutError()
        requested = answer("request_context", reason_code=None, corpus_queries=["определение"])
        result, record, calls = self.run_flow([requested, answer("no_change")], lookup)
        self.assertEqual(json.loads(calls[1]["input"])["retry"]["status"], "timeout")

    def test_outside_patch_rejected(self):
        wrong = answer("proposed_patch", reason_code="defect_confirmed",
                       patch={"blocks": [{"fragment_id": "neighbor", "new_text": "changed"}]})
        result, record, calls = self.run_flow([wrong, wrong])
        self.assertEqual(result["outcome"], "needs_human_decision")
        self.assertIsNone(result["patch"])

    def test_reference_resolution(self):
        targets = [{"fragment_id": "t", "latex": r"\ref{a} \ref{b} % \ref{c}"}]
        catalog = [
            {"fragment_id": "a", "latex": r"\label{a}"},
            {"fragment_id": "b1", "latex": r"\label{b}"},
            {"fragment_id": "b2", "latex": r"\label{b}"},
            {"fragment_id": "c", "latex": r"\label{c}"},
        ]
        self.assertEqual(explicit_links(catalog, targets), {"a": ["a"]})


if __name__ == "__main__":
    unittest.main()
