"""Постоянная очередь обработки замечаний в PostgreSQL."""
import os
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

DOCUMENT_ID = "matcompbook_corpus"
DEADLINE = 120


def connect():
    url = os.getenv("DATABASE_URL")
    if url:
        return psycopg.connect(url, connect_timeout=5)
    return psycopg.connect(host="127.0.0.1", port=5433, dbname="content_revision",
                           user="crc", password=os.environ["CRC_POSTGRES_PASSWORD"],
                           connect_timeout=5)


def enqueue(conn, doc, version, ids, comment, signal_type):
    comment = comment.strip()
    if not 1 <= len(comment) <= 1000 or not ids or len(ids) != len(set(ids)):
        raise ValueError("Нужны уникальные ID и замечание длиной 1–1000 символов.")
    if signal_type not in ("student", "author", "methodist"):
        raise ValueError("Неизвестный тип замечания.")
    with conn.transaction():
        current = conn.execute(
            "SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE", (doc,)
        ).fetchone()
        if not current or current[0] != version:
            raise ValueError("Версия устарела. Выберите фрагменты заново.")
        rows = conn.execute("""
            SELECT f.fragment_id FROM fragment_versions f JOIN retrieval_fragments r
            USING(document_id, document_version, fragment_id)
            WHERE f.document_id=%s AND f.document_version=%s
            AND f.mapping_status='verified' AND f.fragment_id=ANY(%s::text[])
            ORDER BY r.order_index
        """, (doc, version, ids)).fetchall()
        if {r[0] for r in rows} != set(ids):
            raise ValueError("Не все выбранные фрагменты доступны для правки.")
        request_id, job_id = uuid4(), uuid4()
        conn.execute("""
            INSERT INTO change_requests(request_id,document_id,base_version,comment,review_status,signal_type)
            VALUES (%s,%s,%s,%s,'queued',%s)
        """, (request_id, doc, version, comment, signal_type))
        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO request_targets(request_id,document_id,base_version,fragment_id,order_index)
                VALUES (%s,%s,%s,%s,%s)
            """, [(request_id, doc, version, r[0], i) for i, r in enumerate(rows)])
        conn.execute("""
            INSERT INTO jobs(job_id,request_id,job_kind,status)
            VALUES (%s,%s,'process','queued')
        """, (job_id, request_id))
    return {"request_id": str(request_id), "job_id": str(job_id), "status": "queued"}


def expire_jobs(conn):
    # Не повторяем оплаченный вызов после сбоя worker.
    with conn.transaction():
        rows = conn.execute("""
            UPDATE jobs SET status='failed', technical_status='deadline', finished_at=now(),
                elapsed_seconds=extract(epoch FROM now()-created_at)
            WHERE job_kind='process' AND status IN ('queued','running')
            AND created_at + interval '120 seconds' <= now()
            RETURNING request_id
        """).fetchall()
        for (rid,) in rows:
            conn.execute("""
                UPDATE change_requests SET outcome='needs_human_decision',review_status='technical_failure'
                WHERE request_id=%s
            """, (rid,))


def claim(conn):
    with conn.transaction():
        row = conn.execute("""
            SELECT job_id,request_id FROM jobs
            WHERE job_kind='process' AND status='queued'
            AND created_at + interval '120 seconds' > now()
            ORDER BY created_at,job_id FOR UPDATE SKIP LOCKED LIMIT 1
        """).fetchone()
        if not row:
            return None
        job_id, rid = row
        conn.execute("UPDATE jobs SET status='running',started_at=now() WHERE job_id=%s", (job_id,))
        conn.execute("UPDATE change_requests SET review_status='running' WHERE request_id=%s", (rid,))
        doc, version, comment = conn.execute("""
            SELECT document_id,base_version,comment FROM change_requests WHERE request_id=%s
        """, (rid,)).fetchone()
        ids = [x[0] for x in conn.execute("""
            SELECT fragment_id FROM request_targets WHERE request_id=%s ORDER BY order_index
        """, (rid,))]
        remaining = conn.execute("""
            SELECT extract(epoch FROM created_at+interval '120 seconds'-clock_timestamp())
            FROM jobs WHERE job_id=%s
        """, (job_id,)).fetchone()[0]
        from revision_actions import processing_history
        history = processing_history(conn, rid, job_id)
    return dict(job_id=job_id, request_id=rid, scope=(doc, version),
                comment=comment, ids=ids, remaining=float(remaining), history=history)


def finish(conn, job, record, artifacts=None):
    """Записываем результат именно в исходное задание, а не создаём новый запрос."""
    job_id, rid = job["job_id"], job["request_id"]
    doc, version = job["scope"]
    with conn.transaction():
        current = conn.execute("SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE",
                               (doc,)).fetchone()[0]
        status, remaining = conn.execute("""
            SELECT status, extract(epoch FROM created_at+interval '120 seconds'-clock_timestamp())
            FROM jobs WHERE job_id=%s FOR UPDATE
        """, (job_id,)).fetchone()
        if status != "running":
            return
        if current != version or remaining <= 0:
            from revision_workflow import technical_result
            record["technical_status"] = "stale_base" if current != version else "deadline"
            record["answer"] = technical_result("Версия устарела или истёк срок обработки.")
            record["review_status"] = "technical_failure"
            artifacts = None
        technical = record["technical_status"]
        outcome = record["answer"]["outcome"]
        review = record["review_status"]
        if outcome == "proposed_patch" and not artifacts:
            raise ValueError("Патч не прошёл проверку артефактов.")
        if artifacts:
            artifact_dir, candidate_hash, pdf_hash = artifacts
            rev = uuid4()
            revision_no = conn.execute(
                "SELECT coalesce(max(revision_no),0)+1 FROM patch_revisions WHERE request_id=%s",
                (rid,)).fetchone()[0]
            conn.execute("""
                INSERT INTO patch_revisions(revision_id,request_id,job_id,revision_no,status,
                    patch,artifact_dir,candidate_sha256,pdf_sha256)
                VALUES (%s,%s,%s,%s,'verified_preview',%s,%s,%s,%s)
            """, (rev, rid, job_id, revision_no, Jsonb(record["answer"]["patch"]), str(artifact_dir),
                  candidate_hash, pdf_hash))
            conn.execute("""
                INSERT INTO validation_runs(validation_id,revision_id,status,report)
                VALUES (%s,%s,'passed',%s)
            """, (uuid4(), rev, Jsonb(record["block_validation"])))
        conn.execute("""
            UPDATE change_requests SET outcome=%s,review_status=%s WHERE request_id=%s
        """, (outcome, review, rid))
        conn.execute("""
            UPDATE jobs SET status=%s,technical_status=%s,input_tokens=%s,output_tokens=%s,
                cost_rub=%s,elapsed_seconds=extract(epoch FROM clock_timestamp()-created_at),
                trace=%s,finished_at=now() WHERE job_id=%s
        """, ("completed" if technical == "ok" else "failed", technical,
              record.get("input_tokens"), record.get("output_tokens"), record.get("cost_rub"),
              Jsonb(record), job_id))
