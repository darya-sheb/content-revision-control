"""Хранение версий и результатов обработки. Не публикует изменения."""

import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from psycopg.types.json import Jsonb

from fragment_store import load_targets
from patch_preview import PatchError, apply_patch, digest
from revision_service import load_base
from revision_workflow import validate_response


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_catalog(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def copy_immutable(destination, files):
    """Публикует полный набор файлов атомарным переименованием каталога."""
    destination = Path(destination)
    if destination.exists():
        if not destination.is_dir() or any(
            not (destination / name).is_file() or file_hash(destination / name) != file_hash(src)
            for name, src in files.items()
        ):
            raise PatchError(f"Уже существующие артефакты отличаются: {destination}.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".staging-", dir=destination.parent))
    try:
        for name, src in files.items():
            shutil.copyfile(src, tmp / name)
        tmp.rename(destination)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def register_base(connection, source_path, catalog_path, baseline, map_path):
    source_path, catalog_path, baseline, map_path = map(Path, (source_path, catalog_path, baseline, map_path))
    source = source_path.read_bytes().decode("utf-8")
    catalog = read_catalog(catalog_path)
    manifest = read_json(map_path)
    scope = (manifest["document_id"], manifest["document_version"])
    if scope != ("matcompbook_corpus", 1):
        raise PatchError("На этом этапе регистрируется только базовая версия 1.")
    mapping = load_base(source, catalog, scope, baseline, map_path)
    load_targets(connection, source_path, *scope, [x["fragment_id"] for x in catalog], catalog)
    artifact_dir = Path("storage/documents") / scope[0] / f"v{scope[1]}"
    with connection.transaction():
        connection.execute("INSERT INTO documents(document_id) VALUES (%s) ON CONFLICT DO NOTHING",
                           (scope[0],))
        current = connection.execute(
            "SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE", (scope[0],)
        ).fetchone()[0]
        if current not in (None, scope[1]):
            raise PatchError("Документ уже имеет другую текущую версию.")
        copy_immutable(artifact_dir, {
            "document.tex": baseline / "document.tex",
            "document.pdf": baseline / "document.pdf",
            "document.synctex.gz": baseline / "document.synctex.gz",
            "fragments.jsonl": catalog_path,
            "fragment-map.json": map_path,
        })
        if (file_hash(artifact_dir / "document.tex") != manifest["source_sha256"]
                or file_hash(artifact_dir / "document.pdf") != manifest["pdf_sha256"]):
            raise PatchError("Хэши скопированных артефактов не совпали.")
        connection.execute("""
            INSERT INTO document_versions (
                document_id, document_version, version_status, source_sha256, pdf_sha256, artifact_dir
            ) VALUES (%s,%s,'ready',%s,%s,%s)
            ON CONFLICT (document_id, document_version) DO NOTHING
        """, (*scope, digest(source), manifest["pdf_sha256"], str(artifact_dir)))
        row = connection.execute("""
            SELECT source_sha256,pdf_sha256,artifact_dir,version_status FROM document_versions
            WHERE document_id=%s AND document_version=%s
        """, scope).fetchone()
        if row != (digest(source), manifest["pdf_sha256"], str(artifact_dir), "ready"):
            raise PatchError("В БД уже хранится другая версия с этим номером.")
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO fragment_versions(document_id,document_version,fragment_id,mapping_status,mapping)
                VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
            """, [(*scope, fid, value["status"], Jsonb(value)) for fid, value in mapping.items()])
        stored = {fid: value for fid, value in connection.execute("""
            SELECT fragment_id,mapping FROM fragment_versions
            WHERE document_id=%s AND document_version=%s
        """, scope)}
        if stored != mapping:
            raise PatchError("Сохранённая карта БД отличается от новой.")
        connection.execute("UPDATE documents SET current_version=%s WHERE document_id=%s",
                           (scope[1], scope[0]))
    return {"document_id": scope[0], "current_version": scope[1],
            "fragments": len(mapping), "verified": sum(x["status"] == "verified" for x in mapping.values()),
            "artifact_dir": str(artifact_dir)}


def checked_artifacts(record, source, catalog, ids, result_path):
    """Не доверяем одному полю verified_preview: сверяем отчёты и хэши файлов."""
    preview = result_path.parent / "preview"
    answer = record["answer"]
    blocks = answer["patch"]["blocks"]
    entries = {x["fragment_id"]: x for x in catalog}
    candidate, _ = apply_patch(source, entries, ids, blocks)
    report = record["block_validation"]
    if (report["status"] != "block_preview_verified"
            or report["block_mapping_verified"] is not True
            or type(report["block_text_growth"]) is not int
            or report["block_text_growth"] > 300
            or report["base_sha256"] != digest(source)
            or report["candidate_sha256"] != digest(candidate)):
        raise PatchError("Отчёт проверки не подтверждает данный патч.")
    if read_json(preview / "block-validation.json") != report:
        raise PatchError("Отчёт на диске не совпадает с записью обработки.")
    if (preview / "after/document.tex").read_bytes().decode("utf-8") != candidate:
        raise PatchError("Исходник кандидата не совпадает с проверенным патчем.")
    pdf_hash = file_hash(preview / "after/document.pdf")
    if pdf_hash != report["pdf_sha256"]["after"]:
        raise PatchError("PDF кандидата не совпадает с отчётом.")
    files = {"result.json": result_path, "document.tex": preview / "after/document.tex",
             "document.pdf": preview / "after/document.pdf",
             "document.synctex.gz": preview / "after/document.synctex.gz",
             "patch.diff": preview / "patch.diff", "block-validation.json": preview / "block-validation.json",
             "validation.json": preview / "validation.json"}
    return files, digest(candidate), pdf_hash


def import_result(connection, result_path):
    result_path = Path(result_path)
    record = read_json(result_path)
    request = json.loads(record["request"]["input"])
    scope = (request["document_id"], request["document_version"])
    ids, comment = request["target_fragment_ids"], request["change_request"]
    if not isinstance(comment, str) or not comment.strip() or not ids or len(ids) != len(set(ids)):
        raise PatchError("Некорректное замечание или область правки.")
    answer = record["answer"]
    outcome = answer["outcome"]
    if outcome not in ("proposed_patch", "no_change", "needs_human_decision", "invalid_request"):
        raise PatchError("Неизвестный итог обработки.")
    run_key = file_hash(result_path)
    request_id = uuid5(NAMESPACE_URL, "crc/request/" + run_key)
    job_id = uuid5(NAMESPACE_URL, "crc/job/" + run_key)
    revision_id = uuid5(NAMESPACE_URL, "crc/revision/" + run_key)
    validation_id = uuid5(NAMESPACE_URL, "crc/validation/" + run_key)
    with connection.transaction():
        current = connection.execute(
            "SELECT current_version FROM documents WHERE document_id=%s FOR UPDATE", (scope[0],)
        ).fetchone()
        if current is None or current[0] != scope[1]:
            raise PatchError("Базовая версия не является текущей.")
        previous = connection.execute("SELECT request_id FROM jobs WHERE run_key=%s", (run_key,)).fetchone()
        if previous:
            return {"request_id": str(previous[0]), "already_saved": True}
        row = connection.execute("""
            SELECT source_sha256,pdf_sha256,artifact_dir FROM document_versions
            WHERE document_id=%s AND document_version=%s AND version_status='ready'
        """, scope).fetchone()
        if row is None:
            raise PatchError("Версия не зарегистрирована.")
        base_dir = Path(row[2])
        source = (base_dir / "document.tex").read_bytes().decode("utf-8")
        catalog = read_catalog(base_dir / "fragments.jsonl")
        if digest(source) != row[0] or file_hash(base_dir / "document.pdf") != row[1]:
            raise PatchError("Артефакты базовой версии были изменены.")
        targets = load_targets(connection, base_dir / "document.tex", *scope, ids, catalog)
        if {x["fragment_id"]: x["latex"] for x in request["targets"]} != {
                x["fragment_id"]: x["latex"] for x in targets}:
            raise PatchError("Ответ модели относится к другому исходнику.")
        stored = dict(connection.execute("""
            SELECT fragment_id,mapping_status FROM fragment_versions
            WHERE document_id=%s AND document_version=%s
            AND fragment_id=ANY(%s::text[])
        """, (*scope, ids)).fetchall())
        if set(stored) != set(ids):
            raise PatchError("Часть целевых блоков отсутствует в базовой версии.")
        if outcome == "proposed_patch" and any(
                stored.get(block["fragment_id"]) != "verified"
                for block in answer["patch"]["blocks"]):
            raise PatchError("Изменённый блок не имеет проверенной привязки.")

        technical = record["technical_status"]
        verified = outcome == "proposed_patch" and technical == "ok" and record["review_status"] == "verified_preview"
        if outcome == "proposed_patch" and not verified:
            raise PatchError("Нельзя сохранить непроверенный патч как готовое предложение.")
        if technical == "ok":
            validate_response(answer, targets, request["context"], False, scope[1])
        if verified:
            files, candidate_hash, pdf_hash = checked_artifacts(record, source, catalog, ids, result_path)
            if record["block_validation"]["pdf_sha256"]["before"] != row[1]:
                raise PatchError("Проверка сделана по другому базовому PDF.")
        else:
            files, candidate_hash, pdf_hash = {"result.json": result_path}, None, None
        artifact_dir = Path("storage/requests") / str(request_id)
        copy_immutable(artifact_dir, files)
        if file_hash(artifact_dir / "result.json") != run_key:
            raise PatchError("Запись изменилась при копировании.")
        connection.execute("""
            INSERT INTO change_requests(request_id,document_id,base_version,comment,outcome,review_status)
            VALUES (%s,%s,%s,%s,%s,%s)
        """, (request_id, *scope, comment, outcome, record["review_status"]))
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO request_targets(request_id,document_id,base_version,fragment_id,order_index)
                VALUES (%s,%s,%s,%s,%s)
            """, [(request_id, *scope, fid, i) for i, fid in enumerate(ids)])
        connection.execute("""
            INSERT INTO jobs(job_id,request_id,job_kind,status,run_key,replayed,technical_status,
                             input_tokens,output_tokens,cost_rub,elapsed_seconds,trace,finished_at)
            VALUES (%s,%s,'process',%s,%s,%s,%s,%s,%s,%s,%s,%s,now())
        """, (job_id, request_id, "completed" if technical == "ok" else "failed", run_key,
              bool(record.get("replayed")), technical, record.get("input_tokens"), record.get("output_tokens"),
              record.get("cost_rub"), record.get("elapsed_seconds"), Jsonb(record)))
        raw = answer if verified else record.get("model_answer", {})
        if raw.get("outcome") == "proposed_patch" and raw.get("patch"):
            connection.execute("""
                INSERT INTO patch_revisions(revision_id,request_id,job_id,revision_no,status,patch,
                                            artifact_dir,candidate_sha256,pdf_sha256)
                VALUES (%s,%s,%s,1,%s,%s,%s,%s,%s)
            """, (revision_id, request_id, job_id, "verified_preview" if verified else "rejected",
                  Jsonb(raw["patch"]), str(artifact_dir), candidate_hash, pdf_hash))
            report = record["block_validation"] if verified else {
                "preview": record.get("preview"), "error": record.get("validation_error")}
            connection.execute("""
                INSERT INTO validation_runs(validation_id,revision_id,status,report) VALUES (%s,%s,%s,%s)
            """, (validation_id, revision_id, "passed" if verified else "failed", Jsonb(report)))
        else:
            revision_id = None
    return {"request_id": str(request_id), "job_id": str(job_id),
            "revision_id": str(revision_id) if revision_id else None,
            "outcome": outcome, "review_status": record["review_status"],
            "artifact_dir": str(artifact_dir), "current_version": scope[1], "already_saved": False}
