"""Фоновый обработчик. Модель E5 загружается один раз на процесс."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic, sleep

import tiktoken

from context_retrieval import E5Encoder, collect_context
from fragment_store import load_targets
from revision_service import load_base, verify_selection, finish_revision
from revision_store import read_catalog, file_hash, checked_artifacts, copy_immutable
from revision_workflow import run_revision, technical_result
from job_queue import connect, claim, finish, expire_jobs


from telemetry import traced, generation, report_record, flush

@traced("revision-job")
def process(job, config, encoder, tokenizer, key):
    deadline = monotonic() + job["remaining"]
    scope, ids, comment = job["scope"], job["ids"], job["comment"]
    work = Path("storage/work") / str(job["job_id"])
    work.mkdir(parents=True, exist_ok=False)
    path = work / "result.json"
    record = {"approval_available": False, "review_status": "preparing", "replayed": False}
    def save():
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    artifacts = None
    try:
        with connect() as conn:
            row = conn.execute("""
                SELECT v.artifact_dir,v.source_sha256,v.pdf_sha256,d.current_version
                FROM document_versions v JOIN documents d USING(document_id)
                WHERE v.document_id=%s AND v.document_version=%s AND v.version_status='ready'
            """, scope).fetchone()
            if not row or row[3] != scope[1]:
                raise ValueError("Базовая версия уже не текущая.")
            baseline = Path(row[0])
            source_path = baseline / "document.tex"
            if file_hash(source_path) != row[1] or file_hash(baseline / "document.pdf") != row[2]:
                raise ValueError("Хэши исходника или PDF не совпали.")
            source = source_path.read_bytes().decode("utf-8")
            catalog = read_catalog(baseline / "fragments.jsonl")
            mapping = load_base(source, catalog, scope, baseline, baseline / "fragment-map.json")
            verify_selection(ids, mapping, require_verified=False)
            targets = load_targets(conn, source_path, *scope, ids, catalog)
            history = job.get("history")
            search_comment = comment
            if history:
                search_comment += "\n" + "\n".join(history.get("clarifications", []))
                search_comment += "\n" + history.get("request_changes", {}).get("comment", "")
            context, truncated = collect_context(
                conn, scope, source_path, catalog, targets, search_comment, encoder,
                min(monotonic()+5, deadline))
            record["e5_query_truncated"] = truncated
            record["answer"] = run_revision(config, conn, scope, source_path, catalog,
                targets, comment, context, encoder, key, deadline, record, save, tokenizer=tokenizer, history=history)
            costs = [(s.get("response", {}).get("usage") or {}).get("cost_rub")
                     for s in record.get("steps", [])]
            if costs and all(type(c) in (int,float) for c in costs):
                record["cost_rub"] = sum(costs)
        finish_revision(record, source, catalog, targets, scope, mapping, baseline, work, deadline)
        save()
        if record["review_status"] == "verified_preview":
            files, candidate, pdf = checked_artifacts(record, source, catalog, ids, path)
            if record["block_validation"]["pdf_sha256"]["before"] != row[2]:
                raise ValueError("Проверка выполнена на другом PDF.")
            folder = Path("storage/requests") / str(job["request_id"]) / str(job["job_id"])
            copy_immutable(folder, files)
            artifacts = (folder, candidate, pdf)
    except Exception as exc:
        print(type(exc).__name__, str(exc), flush=True)
        record.update(technical_status="processing_error", review_status="technical_failure",
                      answer=technical_result("Обработка не завершена."))
        artifacts = None
        save()
    report_record(
    record,
    request_id=str(job["request_id"]),
    job_id=str(job["job_id"]),
    document_version=scope[1],
    target_fragment_ids=ids,
    )
    save()
    with connect() as conn:
        finish(conn, job, record, artifacts)
    print("Задание завершено:", job["job_id"], record["technical_status"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-build", action="store_true")
    args = parser.parse_args()
    if not args.local_build:
        parser.error("Для локальной отладки нужен --local-build.")
    key = os.environ["GLASNA_API_KEY"]
    config = json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
    encoder = E5Encoder()
    encoder.encode("Линейная алгебра")
    tokenizer = tiktoken.get_encoding("cl100k_base")
    print("Worker готов. Жду задания.", flush=True)
    while True:
        try:
            with connect() as conn:
                expire_jobs(conn)
                job = claim(conn)
            if not job:
                sleep(1)
                continue
            print("Начинаю задание:", job["job_id"], flush=True)
            process(job, config, encoder, tokenizer, key)
            flush()
        except Exception as exc:
            print(type(exc).__name__, str(exc), flush=True)
            sleep(2)


if __name__ == "__main__":
    main()
