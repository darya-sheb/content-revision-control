"""Регистрация начальной версии и импорт результатов в PostgreSQL."""

import argparse
import json
import os
from pathlib import Path

import psycopg

from revision_store import register_base, import_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("register-base")
    init.add_argument("--baseline", type=Path, required=True)
    init.add_argument("--map", type=Path, required=True)
    save = sub.add_parser("save-run")
    save.add_argument("result", type=Path)
    sub.add_parser("list")
    args = parser.parse_args()
    database_url = os.environ.get("DATABASE_URL")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    if not (database_url or password):
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")
    options = {"conninfo": database_url} if database_url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision",
        "user": "crc", "password": password,
    }
    try:
        with psycopg.connect(connect_timeout=5, **options) as connection:
            if args.command == "register-base":
                result = register_base(connection, Path("data/matcompbook_corpus.tex"),
                                       Path("fragments-v1.jsonl"), args.baseline, args.map)
            elif args.command == "save-run":
                result = import_result(connection, args.result)
            else:
                result = {
                    "documents": [dict(zip(("document_id","current_version"), row)) for row in
                                  connection.execute("SELECT document_id,current_version FROM documents ORDER BY document_id")],
                    "requests": [dict(zip(("request_id","document_id","base_version","outcome",
                                           "review_status","job_status","revision_id","revision_status"), row))
                                 for row in connection.execute("""
                                 SELECT r.request_id,r.document_id,r.base_version,r.outcome,r.review_status,
                                        j.status,p.revision_id,p.status
                                 FROM change_requests r
                                 LEFT JOIN jobs j ON j.request_id=r.request_id
                                 LEFT JOIN patch_revisions p ON p.job_id=j.job_id
                                 ORDER BY r.created_at DESC,j.created_at DESC
                                 """)],
                }
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except (OSError, ValueError, KeyError, TypeError, psycopg.Error) as error:
        parser.exit(1, f"Операция не завершена: {error}\n")


if __name__ == "__main__":
    main()
