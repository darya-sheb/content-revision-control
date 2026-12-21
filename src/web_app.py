"""Веб-интерфейс поверх существующего API."""
from pathlib import Path
from uuid import UUID

from fastapi.responses import FileResponse

from api import app
from job_queue import DOCUMENT_ID, connect


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).resolve().parents[1] / "web" / "index.html",
                        media_type="text/html")


@app.get("/api/requests/{request_id}/target-pages")
def target_pages(request_id: UUID):
    """Страницы целевых фрагментов в базовой версии запроса."""
    with connect() as conn:
        rows = conn.execute("""
            SELECT DISTINCT (f.mapping->>'page')::integer AS page
            FROM request_targets t
            JOIN fragment_versions f
                ON f.document_id=t.document_id AND f.document_version=t.base_version
                AND f.fragment_id=t.fragment_id
            WHERE t.request_id=%s AND t.document_id=%s AND f.mapping_status='verified'
            ORDER BY page
        """, (request_id, DOCUMENT_ID)).fetchall()
    return {"pages": [row[0] for row in rows if row[0] is not None]}


from typing import Literal
from fastapi import HTTPException
from pydantic import BaseModel
from revision_actions import requeue, rollback
from patch_preview import PatchError


class Followup(BaseModel):
    expected_job_id: UUID
    kind: Literal["request_changes","clarification"]
    comment: str


class Rollback(BaseModel):
    expected_version: int
    target_version: int
    comment: str


@app.post("/api/requests/{request_id}/followup", status_code=202)
def followup(request_id: UUID, body: Followup):
    try:
        with connect() as conn:
            return requeue(conn,DOCUMENT_ID,request_id,body.expected_job_id,body.kind,body.comment)
    except PatchError as exc:
        raise HTTPException(409,str(exc)) from exc


@app.get("/api/requests/{request_id}/attempts")
def attempts(request_id: UUID):
    with connect() as conn:
        rows=conn.execute("""
            SELECT j.job_id,j.status,j.technical_status,j.trace,f.kind,f.comment,
                   p.revision_id,p.status,p.revision_no,j.created_at
            FROM jobs j JOIN change_requests r USING(request_id)
            LEFT JOIN request_followups f ON f.job_id=j.job_id
            LEFT JOIN patch_revisions p ON p.job_id=j.job_id
            WHERE j.request_id=%s AND r.document_id=%s AND j.job_kind='process'
            ORDER BY j.created_at,j.job_id
        """,(request_id,DOCUMENT_ID)).fetchall()
    return [{"job_id":j,"status":s,"technical_status":technical,
             "outcome":((trace or {}).get("answer") or {}).get("outcome"),
             "explanation":((trace or {}).get("answer") or {}).get("explanation"),
             "kind":kind,"comment":comment,"revision_id":rev,"revision_status":rev_status,
             "revision_no":rev_no,"created_at":created}
            for j,s,technical,trace,kind,comment,rev,rev_status,rev_no,created in rows]


@app.get("/api/versions")
def versions():
    with connect() as conn:
        rows=conn.execute("""
            SELECT v.document_version,v.parent_version,v.created_at,r.restored_version,r.comment
            FROM document_versions v LEFT JOIN version_rollbacks r
            ON r.document_id=v.document_id AND r.new_version=v.document_version
            WHERE v.document_id=%s AND v.version_status='ready'
            ORDER BY v.document_version DESC
        """,(DOCUMENT_ID,)).fetchall()
    return [{"version":v,"parent_version":parent,"created_at":date,
             "restored_version":restored,"comment":comment}
            for v,parent,date,restored,comment in rows]


@app.post("/api/versions/rollback")
def rollback_version(body: Rollback):
    try:
        with connect() as conn:
            return rollback(conn,DOCUMENT_ID,body.expected_version,body.target_version,body.comment)
    except PatchError as exc:
        raise HTTPException(409,str(exc)) from exc
