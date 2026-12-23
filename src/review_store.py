"""Локальное решение методиста и атомарная публикация новой версии."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import NAMESPACE_URL, uuid5
import json

from psycopg.types.json import Jsonb

from patch_preview import PatchError, apply_patch, digest
from pdf_mapping import build_mapping, MAPPING_ALGORITHM
from revision_store import read_catalog, read_json, file_hash, copy_immutable
from version_builder import rebuild_catalog, index_version


from telemetry import traced, generation, report_record, flush

@traced("review-publication")
def decide(connection, revision_id, decision, comment=None):
    """Для локального MVP. Проверка прав пользователя будет на границе API."""
    if decision not in ("approve", "reject"):
        raise PatchError("Поддерживаются approve и reject.")
    started = monotonic()
    with connection.transaction():
        document = connection.execute("""
            SELECT r.document_id FROM patch_revisions p
            JOIN change_requests r ON r.request_id=p.request_id
            WHERE p.revision_id=%s
        """, (revision_id,)).fetchone()
        if not document:
            raise PatchError("Ревизия не найдена.")
        doc = document[0]
        # Все решения по документу сериализуются; читаем предложение после захвата блокировки.
        current = connection.execute("SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE",
                                     (doc,)).fetchone()[0]
        row = connection.execute("""
            SELECT p.request_id,r.base_version,p.status,p.patch,p.artifact_dir,p.candidate_sha256,
                   p.pdf_sha256,p.revision_no,r.review_status
            FROM patch_revisions p JOIN change_requests r ON r.request_id=p.request_id
            WHERE p.revision_id=%s
        """, (revision_id,)).fetchone()
        request_id, base, status, patch, artifact_path, candidate_hash, pdf_hash, revision_no, review_status = row
        key = "publish:" + str(revision_id)
        if status == "approved" and decision == "approve":
            previous = connection.execute("SELECT trace FROM jobs WHERE run_key=%s AND status='completed'",
                                          (key,)).fetchone()
            if previous is None:
                raise PatchError("Не найден исход публикации ранее одобренной ревизии.")
            return dict(previous[0], already_applied=True, current_version=current)
        if status == "rejected" and decision == "reject" and review_status == "rejected_by_methodist":
            return {"revision_id": str(revision_id), "decision": "reject", "current_version": current,
                    "already_applied": True}
        if status != "verified_preview" or review_status != "verified_preview":
            raise PatchError("Ревизия уже закрыта или не прошла обязательные проверки.")
        latest = connection.execute("SELECT max(revision_no) FROM patch_revisions WHERE request_id=%s",
                                    (request_id,)).fetchone()[0]
        if latest != revision_no:
            raise PatchError("Это не последний вариант правки.")
        event_id = uuid5(NAMESPACE_URL, "crc/review/" + str(revision_id) + "/" + decision)
        if decision == "reject":
            connection.execute("UPDATE patch_revisions SET status='rejected' WHERE revision_id=%s",
                               (revision_id,))
            connection.execute("UPDATE change_requests SET review_status='rejected_by_methodist' WHERE request_id=%s",
                               (request_id,))
            connection.execute("""
                INSERT INTO review_events(event_id,request_id,revision_id,decision,comment)
                VALUES (%s,%s,%s,'reject',%s)
            """, (event_id, request_id, revision_id, comment))
            return {"revision_id": str(revision_id), "decision": "reject", "current_version": current,
                    "already_applied": False}
        if current != base:
            raise PatchError("Конфликт версий: базовая редакция уже не текущая.")
        old_scope = (doc, base)
        base_row = connection.execute("""
            SELECT source_sha256,pdf_sha256,artifact_dir FROM document_versions
            WHERE document_id=%s AND document_version=%s AND version_status='ready'
        """, old_scope).fetchone()
        if base_row is None:
            raise PatchError("Базовая версия не готова.")
        old_dir, candidate_dir = Path(base_row[2]), Path(artifact_path)
        source = (old_dir / "document.tex").read_bytes().decode("utf-8")
        if digest(source) != base_row[0] or file_hash(old_dir / "document.pdf") != base_row[1]:
            raise PatchError("Файлы базовой версии были изменены.")
        catalog = read_catalog(old_dir / "fragments.jsonl")
        ids = [row[0] for row in connection.execute("""
            SELECT fragment_id FROM request_targets WHERE request_id=%s ORDER BY order_index
        """, (request_id,))]
        candidate, edits = apply_patch(source, {x["fragment_id"]: x for x in catalog}, ids, patch["blocks"])
        report_row = connection.execute("""
            SELECT report FROM validation_runs WHERE revision_id=%s AND status='passed'
            ORDER BY created_at DESC LIMIT 1
        """, (revision_id,)).fetchone()
        if report_row is None:
            raise PatchError("Нет успешной проверки патча.")
        report = report_row[0]
        if (report.get("mapping_algorithm") != MAPPING_ALGORITHM
                or report["status"] != "block_preview_verified" or report["block_mapping_verified"] is not True
                or type(report["block_text_growth"]) != int or report["block_text_growth"] > 300
                or report["base_sha256"] != base_row[0] or report["candidate_sha256"] != candidate_hash
                or report["pdf_sha256"]["before"] != base_row[1]
                or report["pdf_sha256"]["after"] != pdf_hash
                or report != read_json(candidate_dir / "block-validation.json")
                or candidate_hash != digest(candidate)
                or candidate_hash != file_hash(candidate_dir / "document.tex")
                or pdf_hash != file_hash(candidate_dir / "document.pdf")):
            raise PatchError("Артефакты правки не совпадают с результатом проверки.")
        version = connection.execute("""
            SELECT coalesce(max(document_version),0)+1 FROM document_versions WHERE document_id=%s
        """, (doc,)).fetchone()[0]
        new_scope = (doc, version)
        print(f"Готовлю версию {version}. Текущая версия пока {current}.", flush=True)
        rows = rebuild_catalog(source, candidate, catalog, edits, doc, version)
        mapping = build_mapping(candidate_dir / "document.pdf", rows)
        changed = {x[3] for x in edits}
        if any(mapping[fid]["status"] != "verified" for fid in changed):
            raise PatchError("Изменённый блок потерял привязку при обновлении.")
        old_verified = {x[0] for x in connection.execute("""
            SELECT fragment_id FROM fragment_versions WHERE document_id=%s AND document_version=%s
            AND mapping_status='verified'
        """, old_scope)}
        lost = old_verified - {fid for fid, value in mapping.items() if value["status"] == "verified"}
        if lost:
            raise PatchError(f"Новая версия потеряла проверенные привязки: {len(lost)}.")
        artifact_dir = Path("storage/documents") / doc / f"v{version}-{revision_id}"
        with TemporaryDirectory() as tmp:
            temp = Path(tmp)
            (temp / "fragments.jsonl").write_text("".join(
                json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rows), encoding="utf-8")
            manifest = {"document_id": doc, "document_version": version,
                        "source_sha256": candidate_hash, "pdf_sha256": pdf_hash,
                        "counts": {"verified": sum(x["status"] == "verified" for x in mapping.values()),
                                   "unverified": sum(x["status"] != "verified" for x in mapping.values())},
                        "fragments": mapping}
            (temp / "fragment-map.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True),
                                                   encoding="utf-8")
            copy_immutable(artifact_dir, {
                "document.tex": candidate_dir / "document.tex", "document.pdf": candidate_dir / "document.pdf",
                "document.synctex.gz": candidate_dir / "document.synctex.gz",
                "fragments.jsonl": temp / "fragments.jsonl", "fragment-map.json": temp / "fragment-map.json",
            })
        if (file_hash(artifact_dir / "document.tex") != candidate_hash
                or file_hash(artifact_dir / "document.pdf") != pdf_hash):
            raise PatchError("Копия новой версии отличается от проверенной.")
        connection.execute("""
            INSERT INTO document_versions(document_id,document_version,parent_version,version_status,
                                          source_sha256,pdf_sha256,artifact_dir)
            VALUES (%s,%s,%s,'preparing',%s,%s,%s)
        """, (*new_scope, base, candidate_hash, pdf_hash, str(artifact_dir)))
        indexed = index_version(connection, old_scope, new_scope, rows)
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO fragment_versions(document_id,document_version,fragment_id,mapping_status,mapping)
                VALUES (%s,%s,%s,%s,%s)
            """, [(*new_scope, fid, data["status"], Jsonb(data)) for fid, data in mapping.items()])
        connection.execute("""
            UPDATE document_versions SET version_status='ready'
            WHERE document_id=%s AND document_version=%s
        """, new_scope)
        switched = connection.execute("""
            UPDATE documents SET current_version=%s WHERE document_id=%s AND current_version=%s
        """, (version, doc, base)).rowcount
        if switched != 1:
            raise PatchError("Конфликт при публикации.")
        connection.execute("UPDATE patch_revisions SET status='approved' WHERE revision_id=%s",
                           (revision_id,))
        connection.execute("UPDATE change_requests SET review_status='approved' WHERE request_id=%s",
                           (request_id,))
        connection.execute("""
            INSERT INTO review_events(event_id,request_id,revision_id,decision,comment)
            VALUES (%s,%s,%s,'approve',%s)
        """, (event_id, request_id, revision_id, comment))
        result = {"decision": "approve", "revision_id": str(revision_id), "document_id": doc,
                  "current_version": version, "previous_version": base, "artifact_dir": str(artifact_dir),
                  "fragments": len(rows), "verified": manifest["counts"]["verified"], **indexed,
                  "publication_seconds": round(monotonic() - started, 3), "already_applied": False}
        connection.execute("""
            INSERT INTO jobs(job_id,request_id,job_kind,status,run_key,technical_status,trace,finished_at)
            VALUES (%s,%s,'publish','completed',%s,'ok',%s,now())
        """, (uuid5(NAMESPACE_URL, "crc/" + key), request_id, key, Jsonb(result)))
        return result
