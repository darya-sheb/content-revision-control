"""Локальный HTTP API для интерфейса методиста."""
from pathlib import Path
from typing import Literal
from uuid import UUID

import pymupdf
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from job_queue import DOCUMENT_ID, connect, enqueue, expire_jobs
from patch_preview import PatchError
from review_store import decide
from revision_actions import can_clarify
from display_mapping import complete_display

app = FastAPI(title="Content Revision Control")


class ChangeRequest(BaseModel):
    document_id: str = DOCUMENT_ID
    base_version: int
    target_fragment_ids: list[str]
    comment: str
    signal_type: Literal["student", "author", "methodist"] = "methodist"


class Review(BaseModel):
    decision: Literal["approve", "reject"]
    comment: str | None = None


def version_dir(conn, version):
    row = conn.execute("""
        SELECT artifact_dir FROM document_versions WHERE document_id=%s
        AND document_version=%s AND version_status='ready'
    """, (DOCUMENT_ID, version)).fetchone()
    if not row:
        raise HTTPException(404, "Версия не найдена.")
    return Path(row[0])


@app.get("/api/document")
def document():
    with connect() as conn:
        row = conn.execute("SELECT current_version FROM documents WHERE document_id=%s",
                           (DOCUMENT_ID,)).fetchone()
        if not row or row[0] is None:
            raise HTTPException(404, "Документ не зарегистрирован.")
        version = row[0]
        with pymupdf.open(version_dir(conn, version) / "document.pdf") as pdf:
            pages = len(pdf)
    return {"document_id": DOCUMENT_ID, "current_version": version, "page_count": pages}


@app.get("/api/versions/{version}/pages/{page}")
def page_data(version: int, page: int):
    with connect() as conn:
        folder = version_dir(conn, version)
        with pymupdf.open(folder / "document.pdf") as pdf:
            if not 1 <= page <= len(pdf):
                raise HTTPException(404, "Страница не найдена.")
            rect = pdf[page-1].rect
            width, height = rect.width, rect.height
        rows = conn.execute("""
            SELECT f.fragment_id,f.mapping,r.search_text
            FROM fragment_versions f JOIN retrieval_fragments r
              USING(document_id,document_version,fragment_id)
            WHERE f.document_id=%s AND f.document_version=%s
            AND (f.mapping->>'page')::integer=%s ORDER BY r.order_index
        """, (DOCUMENT_ID, version, page)).fetchall()
    return {"version": version, "page": page, "width": width, "height": height,
            "fragments": complete_display(folder / "document.pdf", page, rows)}


@app.get("/api/versions/{version}/pages/{page}/image")
def page_image(version: int, page: int):
    with connect() as conn:
        folder = version_dir(conn, version)
    with pymupdf.open(folder / "document.pdf") as pdf:
        if not 1 <= page <= len(pdf):
            raise HTTPException(404, "Страница не найдена.")
        png = pdf[page-1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).tobytes("png")
    return Response(content=png, media_type="image/png")


@app.get("/api/versions/{version}/pdf")
def base_pdf(version: int):
    with connect() as conn:
        folder = version_dir(conn, version)
    return FileResponse(folder / "document.pdf", media_type="application/pdf")


@app.post("/api/requests", status_code=202)
def create_request(body: ChangeRequest):
    if body.document_id != DOCUMENT_ID:
        raise HTTPException(404, "Документ не найден.")
    try:
        with connect() as conn:
            return enqueue(conn, body.document_id, body.base_version, body.target_fragment_ids,
                           body.comment, body.signal_type)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/requests")
def list_requests():
    with connect() as conn:
        rows = conn.execute("""
            SELECT request_id,base_version,comment,outcome,review_status,created_at
            FROM change_requests WHERE document_id=%s ORDER BY created_at DESC,request_id DESC LIMIT 100
        """, (DOCUMENT_ID,)).fetchall()
    return [dict(zip(("request_id","base_version","comment","outcome","review_status","created_at"), row))
            for row in rows]


@app.get("/api/requests/{request_id}")
def request_status(request_id: UUID):
    with connect() as conn:
        expire_jobs(conn)
        row = conn.execute("""
            SELECT r.base_version,r.comment,r.outcome,r.review_status,d.current_version
            FROM change_requests r JOIN documents d USING(document_id)
            WHERE r.request_id=%s AND r.document_id=%s
        """, (request_id, DOCUMENT_ID)).fetchone()
        if not row:
            raise HTTPException(404, "Запрос не найден.")
        base, comment, outcome, review, current = row
        job = conn.execute("""
            SELECT job_id,status,technical_status,input_tokens,output_tokens,cost_rub,elapsed_seconds,trace
            FROM jobs WHERE request_id=%s AND job_kind='process' ORDER BY created_at DESC,job_id DESC LIMIT 1
        """, (request_id,)).fetchone()
        rev = conn.execute("""
            SELECT revision_id,status,artifact_dir FROM patch_revisions WHERE request_id=%s AND job_id=%s
        """, (request_id,job[0])).fetchone()
        ids = [r[0] for r in conn.execute("""
            SELECT fragment_id FROM request_targets WHERE request_id=%s ORDER BY order_index
        """, (request_id,))]
    job_id, status, technical, input_tokens, output_tokens, cost, elapsed, trace = job
    answer = (trace or {}).get("answer")
    if status == "failed" and not answer:
        answer = {"outcome":"needs_human_decision", "explanation":"Истёк срок обработки задания.",
                  "patch":None,"next_action":"Повторите обработку позже."}
    ready = bool(rev and rev[1] == "verified_preview" and review == "verified_preview"
                 and base == current)
    # Не отдаём непроверенный патч клиенту.
    if answer and not ready:
        answer = dict(answer, patch=None)
    return {"request_id": request_id, "base_version": base, "current_version": current,
            "target_fragment_ids": ids, "comment": comment, "outcome": outcome,
            "review_status": review, "job_status": status, "technical_status": technical,
            "input_tokens": input_tokens, "output_tokens": output_tokens, "cost_rub": cost,
            "elapsed_seconds": elapsed, "answer": answer,
            "revision_id": rev[0] if rev else None, "approval_available": ready,
            "job_id":job_id,
            "clarification_available":bool(status=="completed" and technical=="ok"
                and base==current and review=="not_required" and can_clarify(answer or {}))}


@app.get("/api/revisions/{revision_id}/pdf")
@app.get("/api/revisions/{revision_id}/diff")
def revision_file(revision_id: UUID, request: Request):
    with connect() as conn:
        row = conn.execute("""
            SELECT p.artifact_dir,p.status FROM patch_revisions p JOIN change_requests r USING(request_id)
            WHERE p.revision_id=%s AND r.document_id=%s
        """, (revision_id, DOCUMENT_ID)).fetchone()
    if not row or row[1] not in ("verified_preview", "approved", "superseded"):
        raise HTTPException(404, "Проверенный предпросмотр недоступен.")
    is_pdf = request.url.path.endswith("/pdf")
    return FileResponse(Path(row[0]) / ("document.pdf" if is_pdf else "patch.diff"),
                        media_type="application/pdf" if is_pdf else "text/plain; charset=utf-8")


@app.post("/api/revisions/{revision_id}/review")
def review_revision(revision_id: UUID, body: Review):
    try:
        with connect() as conn:
            return decide(conn, revision_id, body.decision, body.comment)
    except PatchError as exc:
        raise HTTPException(409, str(exc)) from exc
