"""Локальная обработка: контекст, модель, сборка и проверка черновика."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import psycopg
import tiktoken
from jsonschema import Draft202012Validator, ValidationError

from context_retrieval import E5Encoder, collect_context
from fragment_store import load_targets
from patch_preview import PatchError
from revision_service import load_base, verify_selection, finish_revision
from revision_workflow import run_revision, validate_response, technical_result, fit_context

DOCUMENT_ID = "matcompbook_corpus"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--comment")
    parser.add_argument("--replay", type=Path, help="Проверить ранее сохранённый ответ без API")
    parser.add_argument("--baseline", type=Path, help="Необязательная копия текущей сборки")
    parser.add_argument("--map", type=Path, help="Необязательная копия текущей карты")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="Новая папка обработки")
    parser.add_argument("--local-build", action="store_true", help="Разрешить сборку для локальной отладки (не песочница)")
    args = parser.parse_args()
    if not args.local_build and not args.dry_run:
        parser.error("Подтвердите локальный режим сборки через --local-build.")
    if args.replay and (args.ids or args.comment is not None):
        parser.error("Укажите либо --replay, либо --ids и --comment.")
    if not args.replay and (not args.ids or not (args.comment or "").strip()):
        parser.error("Укажите --ids и непустое --comment.")
    if args.out.exists():
        parser.error("Укажите новую папку результата.")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    database_url = os.environ.get("DATABASE_URL")
    if not (password or database_url):
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")
    options = {"conninfo": database_url} if database_url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision",
        "user": "crc", "password": password,
    }
    key = os.environ.get("GLASNA_API_KEY")
    if not args.replay and not args.dry_run and not key:
        parser.error("Задайте GLASNA_API_KEY.")

    args.out.mkdir(parents=True)
    path = args.out / "result.json"
    record = {"approval_available": False, "review_status": "preparing"}
    def save():
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    startup = monotonic()
    try:
        config = json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
        with psycopg.connect(connect_timeout=5, **options) as connection:
            row = connection.execute("""
                SELECT v.document_version,v.artifact_dir,v.source_sha256,v.pdf_sha256
                FROM documents d JOIN document_versions v
                ON v.document_id=d.document_id AND v.document_version=d.current_version
                WHERE d.document_id=%s AND v.version_status='ready'
            """, (DOCUMENT_ID,)).fetchone()
        if row is None:
            raise PatchError("Нет зарегистрированной текущей версии.")
        scope = (DOCUMENT_ID, row[0])
        base_dir = Path(row[1])
        source_path = base_dir / "document.tex"
        baseline = args.baseline or base_dir
        map_path = args.map or base_dir / "fragment-map.json"
        from revision_store import file_hash
        if file_hash(source_path) != row[2] or file_hash(baseline / "document.pdf") != row[3]:
            raise PatchError("Сборка не совпадает с текущей версией БД.")
        source = source_path.read_bytes().decode("utf-8")
        catalog = [json.loads(x) for x in (base_dir / "fragments.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()]
        mapping = load_base(source, catalog, scope, baseline, map_path)
        print("Текущая версия:", scope[1], flush=True)
        if args.replay:
            replay = json.loads(args.replay.read_text(encoding="utf-8"))
            request = json.loads(replay["request"]["input"])
            if (request["document_id"], request["document_version"]) != scope:
                raise PatchError("Сохранённый ответ относится к другой версии.")
            ids = request["target_fragment_ids"]
            comment = request["change_request"]
        else:
            ids, comment = args.ids, args.comment
        verify_selection(ids, mapping, require_verified=False)
        encoder = tokenizer = None
        if not args.replay:
            print("Загружаю E5.", flush=True)
            encoder = E5Encoder()
            encoder.encode("Линейная алгебра")
            tokenizer = tiktoken.get_encoding("cl100k_base")
        startup_seconds = round(monotonic() - startup, 3)
        started = monotonic()
        deadline = started + 120
        with psycopg.connect(connect_timeout=5, **options) as connection:
            targets = load_targets(connection, source_path, *scope, ids, catalog)
            if args.replay:
                if {x["fragment_id"]: x["latex"] for x in targets} != {
                        x["fragment_id"]: x["latex"] for x in request["targets"]}:
                    raise PatchError("Сохранённый ответ относится к другому исходнику.")
                if replay.get("technical_status") != "ok":
                    raise PatchError("Сохранённый ответ завершился техническим отказом.")
                answer = replay["answer"]
                Draft202012Validator(config["schema"]).validate(answer)
                validate_response(answer, targets, request["context"], False, scope[1])
                record.update(request=replay["request"], answer=answer, technical_status="ok",
                              replayed=True, original_run=str(args.replay),
                              input_tokens=0, output_tokens=0, cost_rub=0,
                              original_cost_rub=replay.get("cost_rub"), steps=[])
                print("Использую сохранённый ответ. API не вызывается.", flush=True)
            else:
                with connection.transaction():
                    context, truncated = collect_context(
                        connection, scope, source_path, catalog, targets, comment, encoder,
                        min(started + 5, deadline),
                    )
                record["e5_query_truncated"] = truncated
                if args.dry_run:
                    payload, included, estimate, omitted = fit_context(config, scope, comment, targets, context, tokenizer)
                    record.update(request=payload, context_ids=[x["fragment_id"] for x in included],
                                  estimated_input_tokens=estimate, omitted_context_ids=omitted,
                                  technical_status="dry_run")
                    save()
                    print(json.dumps(json.loads(payload["input"]), ensure_ascii=False, indent=2))
                    print("API не вызывался.")
                    return
                answer = run_revision(config, connection, scope, source_path, catalog,
                                      targets, comment, context, encoder, key, deadline,
                                      record, save, tokenizer=tokenizer)
                record["answer"] = answer
                costs = [(s.get("response", {}).get("usage") or {}).get("cost_rub")
                         for s in record["steps"]]
                if costs and all(type(cost) in (int, float) for cost in costs):
                    record["cost_rub"] = sum(costs)
                record["replayed"] = False
        print("Исход модели:", record["answer"]["outcome"], flush=True)
        record["startup_seconds"] = startup_seconds
        record["generation_seconds"] = round(monotonic() - started, 3)
        save()
        finish_revision(record, source, catalog, targets, scope, mapping, baseline,
                        args.out, deadline)
        record["elapsed_seconds"] = round(monotonic() - started, 3)
        save()
        print(json.dumps({k: record.get(k) for k in (
            "technical_status", "review_status", "approval_available", "replayed",
            "cost_rub", "generation_seconds", "validation_seconds", "elapsed_seconds",
            "validation_error"
        )}, ensure_ascii=False, indent=2))
        print("Результат:", path)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ValidationError,
            psycopg.Error) as error:
        record["technical_status"] = "preparation_error"
        record["review_status"] = "rejected"
        record["error"] = str(error)
        record["answer"] = technical_result("Не удалось завершить обработку.")
        save()
        parser.exit(1, f"Обработка не завершена: {error}\n")
    if record["technical_status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
