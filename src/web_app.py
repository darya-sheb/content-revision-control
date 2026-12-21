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
