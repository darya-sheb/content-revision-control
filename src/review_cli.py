"""Локальные решения методиста."""

import argparse
import json
import os
from uuid import UUID

import psycopg

from review_store import decide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decision", choices=["approve", "reject"])
    parser.add_argument("revision_id", type=UUID)
    parser.add_argument("--comment")
    args = parser.parse_args()
    url = os.environ.get("DATABASE_URL")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    if not (url or password):
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")
    options = {"conninfo": url} if url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision",
        "user": "crc", "password": password,
    }
    try:
        with psycopg.connect(connect_timeout=5, **options) as connection:
            result = decide(connection, args.revision_id, args.decision, args.comment)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, psycopg.Error) as error:
        parser.exit(1, f"Решение не применено: {error}\n")


if __name__ == "__main__":
    main()
