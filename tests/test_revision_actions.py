"""Проверки локальной логики без платного API."""
import json
import unittest
from contextlib import nullcontext
from uuid import uuid4

from revision_actions import requeue, processing_history, rollback
from revision_workflow import make_payload
from patch_preview import PatchError


class Result:
    def __init__(self, row=None, rows=None):
        self.row = row
        self.rows = rows or []

    def fetchone(self):
        return self.row

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, job, answer, review, current=2):
        self.job = job
        self.answer = answer
        self.review = review
        self.current = current
        self.rev = uuid4()
        self.statements = []

    def transaction(self):
        return nullcontext()

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        self.statements.append((sql, params))
        if sql.startswith("SELECT current_version"):
            return Result((self.current,))
        if sql.startswith("SELECT base_version"):
            return Result((2,self.review))
        if sql.startswith("SELECT job_id,status"):
            return Result((self.job,"completed","ok",{"answer":self.answer}))
        if sql.startswith("SELECT revision_id"):
            return Result((self.rev,))
        return Result()


class RevisionActionsTests(unittest.TestCase):
    def test_request_changes_creates_job_and_supersedes(self):
        rid,job=uuid4(),uuid4()
        conn=FakeConnection(job,{"outcome":"proposed_patch"},"verified_preview")
        result=requeue(conn,"doc",rid,job,"request_changes","Уточни условие.")
        self.assertEqual(result["request_id"],str(rid))
        self.assertNotEqual(result["job_id"],str(job))
        self.assertTrue(any("status='superseded'" in s for s,_ in conn.statements))
        self.assertTrue(any("INSERT INTO review_events" in s for s,_ in conn.statements))

    def test_clarification_keeps_request(self):
        rid,job=uuid4(),uuid4()
        conn=FakeConnection(job,{"outcome":"needs_human_decision","reason_code":"unclear_request"},"not_required")
        result=requeue(conn,"doc",rid,job,"clarification","Обозначение матрицы.")
        self.assertEqual(result["request_id"],str(rid))
        self.assertFalse(any("status='superseded'" in s for s,_ in conn.statements))

    def test_stale_version_and_duplicate(self):
        rid,job=uuid4(),uuid4()
        for conn,expected in [
            (FakeConnection(job,{"outcome":"proposed_patch"},"verified_preview",3),job),
            (FakeConnection(job,{"outcome":"proposed_patch"},"verified_preview"),uuid4()),
        ]:
            with self.assertRaises(PatchError):
                requeue(conn,"doc",rid,expected,"request_changes","Исправь.")
            self.assertFalse(any(s.startswith("INSERT") for s,_ in conn.statements))

    def test_rollback_requires_current_version(self):
        conn=FakeConnection(uuid4(),{},"",3)
        with self.assertRaises(PatchError):
            rollback(conn,"doc",2,1,"Проверка отката.")
        self.assertFalse(any(s.startswith("INSERT") for s,_ in conn.statements))

    def test_history_in_both_model_calls(self):
        config={"schema":{"properties":{"outcome":{"enum":["proposed_patch"]}}},
                "instructions":"SYSTEM","first_step":"FIRST","final_step":"FINAL"}
        history={"clarifications":["Обозначение матрицы."],"request_changes":{"comment":"Исправь.","previous_patch":{"blocks":[]}}}
        for step in (True,False):
            payload=make_payload(config,("doc",2),"Исходное замечание",
                         [{"fragment_id":"f","latex":"OLD"}],[],step,200,history=history)
            data=json.loads(payload["input"])
            self.assertEqual(data["history"],history)
            self.assertEqual(data["targets"][0]["latex"],"OLD")
            self.assertIn("SYSTEM",payload["instructions"])
            self.assertIn("не от предыдущего патча",payload["instructions"])

    def test_processing_history(self):
        first,last=uuid4(),uuid4()
        patch={"blocks":[{"fragment_id":"f","new_text":"NEW"}]}
        class HistoryConnection:
            def execute(self,*args):
                return Result(rows=[
                    (first,"request_changes","Исправь.",{"answer":{"explanation":"Старое"}},patch),
                    (last,"clarification","Матрица.",{"answer":{"next_action":"Что обозначает?"}},None)
                ])
        history=processing_history(HistoryConnection(),uuid4(),last)
        self.assertEqual(history["clarifications"],["Матрица."])
        self.assertEqual(history["request_changes"]["previous_patch"],patch)
        self.assertEqual(history["previous_question"],"Что обозначает?")


if __name__=="__main__":
    unittest.main()
