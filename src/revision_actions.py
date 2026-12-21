"""Повторная обработка и откат опубликованной версии."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from psycopg.types.json import Jsonb

from patch_preview import PatchError
from revision_service import load_base
from revision_store import copy_immutable, file_hash, read_catalog, read_json
from version_builder import index_version


def can_clarify(answer):
    return (answer.get("outcome") == "needs_human_decision"
            and answer.get("reason_code") in ("unclear_request", "insufficient_context"))


def requeue(conn, doc, rid, expected_job, kind, comment):
    comment = comment.strip()
    if not 1 <= len(comment) <= 1000 or kind not in ("request_changes","clarification"):
        raise PatchError("Нужно уточнение длиной 1–1000 символов.")
    with conn.transaction():
        current = conn.execute("SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE",
                               (doc,)).fetchone()
        row = conn.execute("""
            SELECT base_version,review_status FROM change_requests
            WHERE request_id=%s AND document_id=%s
        """, (rid,doc)).fetchone()
        if not current or not row or current[0] != row[0]:
            raise PatchError("Запрос не найден или базовая версия устарела.")
        base, review = row
        previous = conn.execute("""
            SELECT job_id,status,technical_status,trace FROM jobs
            WHERE request_id=%s AND job_kind='process'
            ORDER BY created_at DESC,job_id DESC LIMIT 1
        """, (rid,)).fetchone()
        if not previous or previous[0] != expected_job or previous[1:3] != ("completed","ok"):
            raise PatchError("Результат уже изменился или обработка не завершена.")
        answer = (previous[3] or {}).get("answer") or {}
        revision = None
        if kind == "request_changes":
            if review != "verified_preview" or answer.get("outcome") != "proposed_patch":
                raise PatchError("Доработка доступна только для проверенного предложения.")
            rev = conn.execute("""
                SELECT revision_id FROM patch_revisions WHERE request_id=%s AND job_id=%s
                AND status='verified_preview'
            """, (rid,expected_job)).fetchone()
            if not rev:
                raise PatchError("Нет активного проверенного патча.")
            revision = rev[0]
            conn.execute("UPDATE patch_revisions SET status='superseded' WHERE revision_id=%s",(revision,))
            conn.execute("""
                INSERT INTO review_events(event_id,request_id,revision_id,decision,comment)
                VALUES (%s,%s,%s,'request_changes',%s)
            """, (uuid4(),rid,revision,comment))
        elif review != "not_required" or not can_clarify(answer):
            raise PatchError("Уточнение недоступно для данного результата.")
        job = uuid4()
        conn.execute("""
            INSERT INTO jobs(job_id,request_id,job_kind,status) VALUES (%s,%s,'process','queued')
        """,(job,rid))
        conn.execute("""
            INSERT INTO request_followups(job_id,request_id,previous_job_id,kind,comment,revision_id)
            VALUES (%s,%s,%s,%s,%s,%s)
        """,(job,rid,expected_job,kind,comment,revision))
        conn.execute("""
            UPDATE change_requests SET outcome=NULL,review_status='queued' WHERE request_id=%s
        """,(rid,))
    return {"request_id":str(rid),"job_id":str(job),"status":"queued","base_version":base}


def processing_history(conn, rid, job_id):
    """Текущие уточнения и последнее предложение; старые ответы остаются в БД."""
    rows = conn.execute("""
        SELECT f.job_id,f.kind,f.comment,j.trace,p.patch
        FROM request_followups f JOIN jobs j ON j.job_id=f.previous_job_id
        LEFT JOIN patch_revisions p ON p.revision_id=f.revision_id
        WHERE f.request_id=%s ORDER BY f.created_at,f.job_id
    """,(rid,)).fetchall()
    if not rows:
        return None
    # У запроса в один момент времени может быть только одна активная обработка.
    if rows[-1][0] != job_id:
        raise PatchError("История не соответствует активному заданию.")
    history = {"clarifications": [r[2] for r in rows if r[1]=="clarification"]}
    _,kind,comment,trace,patch = rows[-1]
    previous = (trace or {}).get("answer") or {}
    # После уточнения сохраняем последнее замечание к предыдущему патчу, если оно было.
    proposals = [r for r in rows if r[1]=="request_changes"]
    if proposals:
        _,_,feedback,old_trace,old_patch=proposals[-1]
        history["request_changes"] = {"comment":feedback,"previous_patch":old_patch,
            "previous_explanation":((old_trace or {}).get("answer") or {}).get("explanation")}
    if kind=="clarification":
        history["previous_question"]=previous.get("next_action")
    return history


def rollback(conn, doc, expected, target, comment):
    """Создать новую версию из проверенного исторического снимка без вызова LLM."""
    started=monotonic()
    comment=comment.strip()
    if not 1 <= len(comment) <= 1000:
        raise PatchError("Укажите причину отката (1–1000 символов).")
    with conn.transaction():
        row=conn.execute("SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE",
                         (doc,)).fetchone()
        if not row or row[0]!=expected or not 1 <= target < expected:
            raise PatchError("Текущая версия изменилась или выбрана неверная версия отката.")
        old_scope=(doc,target)
        old=conn.execute("""
            SELECT artifact_dir,source_sha256,pdf_sha256 FROM document_versions
            WHERE document_id=%s AND document_version=%s AND version_status='ready'
        """,old_scope).fetchone()
        if not old:
            raise PatchError("Историческая версия не готова.")
        folder=Path(old[0])
        source=(folder/"document.tex").read_bytes().decode("utf-8")
        if file_hash(folder/"document.tex")!=old[1] or file_hash(folder/"document.pdf")!=old[2]:
            raise PatchError("Исторические артефакты изменены.")
        rows=read_catalog(folder/"fragments.jsonl")
        mapping=load_base(source,rows,old_scope,folder,folder/"fragment-map.json")
        stored={fid:value for fid,value in conn.execute("""
            SELECT fragment_id,mapping FROM fragment_versions WHERE document_id=%s AND document_version=%s
        """,old_scope)}
        if stored != mapping:
            raise PatchError("Историческая карта БД не совпадает с артефактом.")
        version=conn.execute("SELECT coalesce(max(document_version),0)+1 FROM document_versions WHERE document_id=%s",
                             (doc,)).fetchone()[0]
        new_scope=(doc,version)
        rollback_id=uuid4()
        destination=Path("storage/documents")/doc/f"v{version}-rollback-{rollback_id}"
        for fragment in rows:
            fragment["document_version"]=version
        manifest=read_json(folder/"fragment-map.json")
        manifest["document_version"]=version
        with TemporaryDirectory() as directory:
            temp=Path(directory)
            (temp/"fragments.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in rows),encoding="utf-8")
            (temp/"fragment-map.json").write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True),encoding="utf-8")
            copy_immutable(destination,{name:folder/name for name in ("document.tex","document.pdf","document.synctex.gz")} |
                           {name:temp/name for name in ("fragments.jsonl","fragment-map.json")})
        load_base(source,rows,new_scope,destination,destination/"fragment-map.json")
        conn.execute("""
            INSERT INTO document_versions(document_id,document_version,parent_version,version_status,source_sha256,pdf_sha256,artifact_dir)
            VALUES (%s,%s,%s,'preparing',%s,%s,%s)
        """,(*new_scope,expected,old[1],old[2],str(destination)))
        indexed=index_version(conn,old_scope,new_scope,rows)
        with conn.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO fragment_versions(document_id,document_version,fragment_id,mapping_status,mapping)
                VALUES (%s,%s,%s,%s,%s)
            """,[(*new_scope,fid,value["status"],Jsonb(value)) for fid,value in mapping.items()])
        conn.execute("UPDATE document_versions SET version_status='ready' WHERE document_id=%s AND document_version=%s",new_scope)
        conn.execute("""
            INSERT INTO version_rollbacks(rollback_id,document_id,previous_version,restored_version,new_version,comment)
            VALUES (%s,%s,%s,%s,%s,%s)
        """,(rollback_id,doc,expected,target,version,comment))
        conn.execute("UPDATE documents SET current_version=%s WHERE document_id=%s",(version,doc))
    return {"rollback_id":str(rollback_id),"previous_version":expected,"restored_version":target,
            "current_version":version,**indexed,"publication_seconds":round(monotonic()-started,3)}
