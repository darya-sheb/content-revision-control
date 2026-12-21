"""Запуск общего оркестратора из терминала."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import psycopg
import tiktoken

from context_retrieval import E5Encoder, collect_context
from fragment_store import load_targets
from revision_workflow import fit_context, run_revision, technical_result

SCOPE = ("matcompbook_corpus", 1)
SOURCE = "data/matcompbook_corpus.tex"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--comment", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.comment.strip():
        parser.error("Замечание не должно быть пустым.")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    database_url = os.environ.get("DATABASE_URL")
    if not (password or database_url):
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")
    options = {"conninfo": database_url} if database_url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision",
        "user": "crc", "password": password,
    }
    key = os.environ.get("GLASNA_API_KEY")
    if not args.dry_run and not key:
        parser.error("Задайте GLASNA_API_KEY.")

    record = {}
    def save():
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        startup = monotonic()
        config = json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
        catalog = [json.loads(x) for x in Path("fragments-v1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        tokenizer = tiktoken.get_encoding("cl100k_base")
        encoder = None
        if not args.target_only:
            print("Загружаю E5.", flush=True)
            encoder = E5Encoder()
            encoder.encode("Линейная алгебра")
        record["startup_seconds"] = round(monotonic() - startup, 3)
        print("Подготовка локальных моделей (с):", record["startup_seconds"], flush=True)
        started = monotonic()
        deadline = started + 120
        with psycopg.connect(connect_timeout=5, **options) as connection:
            targets = load_targets(connection, SOURCE, *SCOPE, args.ids, catalog)
            print("Найдено блоков:", len(targets), flush=True)
            context, truncated = [], False
            if encoder is not None:
                with connection.transaction():
                    context, truncated = collect_context(
                        connection, SCOPE, SOURCE, catalog, targets, args.comment, encoder,
                        min(started + 5, deadline),
                    )
            payload, included, estimate, omitted = fit_context(
                config, SCOPE, args.comment, targets, context, tokenizer, first=not args.target_only
            )
            record.update(request=payload, context_ids=[x["fragment_id"] for x in included],
                          initial_omitted_ids=omitted, e5_query_truncated=truncated,
                          estimated_input_tokens=estimate)
            for item in included:
                print(f"  {item['kind']}: {item['fragment_id']} — {item['context_latex'][:180]}")
            print("Оценка входных токенов с запасом:", estimate)
            save()
            if args.dry_run:
                print("API не вызывался.")
                return
            answer = run_revision(
                config, connection, SCOPE, SOURCE, catalog, targets, args.comment,
                included, encoder, key, deadline, record, save,
                target_only=args.target_only, tokenizer=tokenizer,
            )
        record["elapsed_seconds"] = round(monotonic() - started, 3)
        record["answer"] = answer
        costs = [(s.get("response", {}).get("usage") or {}).get("cost_rub") for s in record["steps"]]
        if costs and all(type(cost) in (int, float) for cost in costs):
            record["cost_rub"] = sum(costs)
        save()
        print(json.dumps(answer, ensure_ascii=False, indent=2))
        print("Вызовов:", len(record["steps"]))
        print("Входных токенов:", record.get("input_tokens"))
        print("Выходных токенов:", record.get("output_tokens"))
        print("Стоимость (руб.):", record.get("cost_rub"))
        print("Технический статус:", record["technical_status"])
        print("Время обработки (с):", record["elapsed_seconds"])
    except (OSError, ValueError, KeyError, RuntimeError, psycopg.Error) as error:
        record["technical_status"] = "preparation_error"
        record["error"] = str(error)
        record["answer"] = technical_result("Не удалось подготовить вход для обработки.")
        save()
        print("Обработка не завершена:", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
