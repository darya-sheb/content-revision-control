"""Проверяет сохранённый результат оркестратора и строит черновик PDF."""

import argparse
import json
import os
from pathlib import Path

import psycopg
from jsonschema import Draft202012Validator, ValidationError

from fragment_store import load_targets
from patch_preview import prepare_preview, PatchError
from revision_workflow import validate_response

SOURCE = Path("data/matcompbook_corpus.tex")
CATALOG = Path("fragments-v1.jsonl")
SCOPE = ("matcompbook_corpus", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="JSON, сохранённый revision_cli.py")
    parser.add_argument("--out", type=Path, required=True, help="Новая папка для предпросмотра")
    parser.add_argument("--local-build", action="store_true",
                        help="Разрешить локальную сборку предварительно просмотренного LaTeX")
    args = parser.parse_args()
    if not args.local_build:
        parser.error("Для локальной отладки просмотрите new_text и укажите --local-build.")
    if args.out.exists():
        parser.error("Выходная папка уже существует. Укажите новую.")
    database_url = os.environ.get("DATABASE_URL")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    if not (database_url or password):
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")
    options = {"conninfo": database_url} if database_url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision",
        "user": "crc", "password": password,
    }
    try:
        record = json.loads(args.result.read_text(encoding="utf-8"))
        if record.get("technical_status") != "ok":
            raise PatchError("Оркестратор завершился техническим отказом.")
        answer = record["answer"]
        if answer["outcome"] != "proposed_patch":
            raise PatchError("Результат не содержит предложенного патча.")
        request = json.loads(record["request"]["input"])
        if (request["document_id"], request["document_version"]) != SCOPE:
            raise PatchError("Запрос относится к другой версии документа.")
        config = json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
        Draft202012Validator(config["schema"]).validate(answer)
        source = SOURCE.read_bytes().decode("utf-8")
        catalog = [json.loads(line) for line in CATALOG.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        target_ids = request["target_fragment_ids"]
        # Проверяем точный исходник, версию и диапазоны по существующему хранилищу.
        with psycopg.connect(connect_timeout=5, **options) as connection:
            targets = load_targets(connection, SOURCE, *SCOPE, target_ids, catalog)
        if {x["fragment_id"]: x["latex"] for x in request["targets"]} != {
                x["fragment_id"]: x["latex"] for x in targets}:
            raise PatchError("Исходник отличается от переданного модели.")
        entries = {x["fragment_id"]: x for x in catalog}
        if len(entries) != len(catalog) or any(
            (x["document_id"], x["document_version"]) != SCOPE
            or not 0 <= x["start_offset"] < x["end_offset"] <= len(source)
            or source[x["start_offset"]:x["end_offset"]] != x["latex"]
            for x in catalog
        ):
            raise PatchError("Каталог не соответствует исходнику базовой версии.")
        validate_response(answer, targets, request["context"], False, SCOPE[1])
        report = prepare_preview(source, entries, target_ids, answer["patch"]["blocks"], args.out)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("Результаты:", args.out)
        if report["status"] != "preview_ready":
            raise SystemExit(1)
    except (OSError, ValueError, KeyError, TypeError, ValidationError, psycopg.Error) as error:
        parser.exit(1, f"Проверка не завершена: {error}\n")


if __name__ == "__main__":
    main()
