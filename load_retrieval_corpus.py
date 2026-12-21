"""Готовит поисковые чанки из каталога фрагментов и импортирует их в PostgreSQL."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import psycopg
from psycopg.types.json import Jsonb
from razdel import sentenize
from tokenizers import Tokenizer


TOKENIZER_MODEL = "intfloat/multilingual-e5-small"
TOKENIZER_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
TOKEN_LIMIT = 512
PASSAGE_PREFIX = "passage: "

SCHEMA = """
CREATE TABLE IF NOT EXISTS retrieval_imports (
    document_id text NOT NULL,
    document_version integer NOT NULL CHECK (document_version > 0),
    snapshot_sha256 text NOT NULL,
    PRIMARY KEY (document_id, document_version)
);

CREATE TABLE IF NOT EXISTS retrieval_fragments (
    document_id text NOT NULL,
    document_version integer NOT NULL,
    fragment_id text NOT NULL,
    order_index integer NOT NULL CHECK (order_index >= 0),
    fragment_kind text NOT NULL,
    section_id text,
    pdf_page integer,
    start_offset integer NOT NULL CHECK (start_offset >= 0),
    end_offset integer NOT NULL CHECK (end_offset > start_offset),
    tex_line_start integer NOT NULL CHECK (tex_line_start >= 1),
    tex_line_end integer NOT NULL CHECK (tex_line_end >= tex_line_start),
    search_text text NOT NULL,
    search_units jsonb NOT NULL,
    PRIMARY KEY (document_id, document_version, fragment_id),
    UNIQUE (document_id, document_version, order_index),
    FOREIGN KEY (document_id, document_version)
        REFERENCES retrieval_imports (document_id, document_version)
);

CREATE TABLE IF NOT EXISTS retrieval_chunks (
    document_id text NOT NULL,
    document_version integer NOT NULL,
    fragment_id text NOT NULL,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    chunk_text text NOT NULL CHECK (chunk_text <> ''),
    e5_token_count integer NOT NULL CHECK (e5_token_count BETWEEN 1 AND 512),
    PRIMARY KEY (document_id, document_version, fragment_id, chunk_index),
    FOREIGN KEY (document_id, document_version, fragment_id)
        REFERENCES retrieval_fragments (document_id, document_version, fragment_id)
);
"""


def read_catalog(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError("Каталог фрагментов пуст.")
    scope = {(row["document_id"], row["document_version"]) for row in rows}
    if len(scope) != 1:
        raise ValueError("Ожидается каталог одного документа и одной версии.")
    if len({row["fragment_id"] for row in rows}) != len(rows):
        raise ValueError("В каталоге повторяются ID фрагментов.")
    rows.sort(key=lambda row: row["order"])
    previous_end = 0
    for index, row in enumerate(rows):
        if row["order"] != index or row["start_offset"] < previous_end:
            raise ValueError(f"Неверный порядок или пересечение диапазонов в {row['fragment_id']}.")
        if len(row["latex"]) != row["end_offset"] - row["start_offset"]:
            raise ValueError(f"Длина LaTeX не соответствует диапазону в {row['fragment_id']}.")
        if not row["search_units"] or any(
            kind not in {"text", "math"} or not value.strip()
            for kind, value in row["search_units"]
        ):
            raise ValueError(f"Некорректные поисковые единицы в {row['fragment_id']}.")
        previous_end = row["end_offset"]
    return scope.pop(), rows


def load_tokenizer(local_path):
    if local_path:
        tokenizer = Tokenizer.from_file(str(local_path))
    else:
        tokenizer = Tokenizer.from_pretrained(TOKENIZER_MODEL, revision=TOKENIZER_REVISION)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def sentences(units):
    """Скрывает формулы от razdel и восстанавливает их после деления на предложения."""
    marker = "CRCFormulaSlot"
    while any(marker in value for _, value in units):
        marker += "X"
    formulas = {}
    parts = []
    for kind, value in units:
        if kind == "math":
            key = f"{marker}{len(formulas)}X"
            formulas[key] = value
            parts.append(key)
        else:
            parts.append(value)

    pattern = re.compile(rf"({marker}[0-9]+X)")
    for sentence in sentenize(" ".join(parts)):
        yield [
            ("math", formulas[part]) if part in formulas else ("text", part.strip())
            for part in pattern.split(sentence.text)
            if part.strip()
        ]


def split_fragment(fragment, tokenizer):
    def count(text):
        return len(tokenizer.encode(PASSAGE_PREFIX + text, add_special_tokens=True).ids)

    def pack(parts):
        current = ""
        for part in parts:
            joined = f"{current} {part}".strip()
            if current and count(joined) > TOKEN_LIMIT:
                yield current
                current = part
            else:
                current = joined
        if current:
            yield current

    def prepare():
        for sentence in sentences(fragment["search_units"]):
            sentence = [
                (kind, "[формула]" if kind == "math" and count(value) > TOKEN_LIMIT else value)
                for kind, value in sentence
            ]
            text = " ".join(value for _, value in sentence)
            if count(text) <= TOKEN_LIMIT:
                yield text
                continue
            words = [
                piece
                for kind, value in sentence
                for piece in ([value] if kind == "math" else value.split())
            ]
            if any(count(word) > TOKEN_LIMIT for word in words):
                raise ValueError(f"Отдельное слово превышает лимит в {fragment['fragment_id']}.")
            yield from pack(words)

    for text in pack(prepare()):
        yield text, count(text)


def import_corpus(connection, scope, fragments, chunks, fingerprint):
    fragments_sql = """
        INSERT INTO retrieval_fragments (
            document_id, document_version, fragment_id, order_index, fragment_kind,
            section_id, pdf_page, start_offset, end_offset, tex_line_start,
            tex_line_end, search_text, search_units
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    chunks_sql = """
        INSERT INTO retrieval_chunks (
            document_id, document_version, fragment_id, chunk_index, chunk_text, e5_token_count
        ) VALUES (%s, %s, %s, %s, %s, %s)
    """
    with connection.transaction(), connection.cursor() as cursor:
        # Сериализует импорт и первичное создание таблиц.
        cursor.execute("SELECT pg_advisory_xact_lock(1939181186)")
        cursor.execute(SCHEMA)
        cursor.execute(
            """
            INSERT INTO retrieval_imports (document_id, document_version, snapshot_sha256)
            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING snapshot_sha256
            """,
            (*scope, fingerprint),
        )
        if cursor.fetchone() is None:
            cursor.execute(
                """
                SELECT snapshot_sha256 FROM retrieval_imports
                WHERE document_id = %s AND document_version = %s
                """,
                scope,
            )
            if cursor.fetchone()[0] != fingerprint:
                raise ValueError("Эта версия уже загружена с другим каталогом или набором чанков.")
            for table, expected in (
                ("retrieval_fragments", len(fragments)), ("retrieval_chunks", len(chunks))
            ):
                cursor.execute(
                    f"SELECT count(*) FROM {table} WHERE document_id = %s AND document_version = %s",
                    scope,
                )
                if cursor.fetchone()[0] != expected:
                    raise ValueError("Количество записей в ранее загруженной версии не совпадает.")
            return False

        cursor.executemany(
            fragments_sql,
            [
                (*scope, row["fragment_id"], row["order"], row["fragment_kind"],
                 row["section_id"], row["pdf_page"], row["start_offset"], row["end_offset"],
                 row["tex_line_start"], row["tex_line_end"], row["search_text"],
                 Jsonb(row["search_units"]))
                for row in fragments
            ],
        )
        cursor.executemany(chunks_sql, [(*scope, *chunk) for chunk in chunks])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Путь к fragments-v1.jsonl")
    parser.add_argument("--tokenizer", type=Path, help="Локальный tokenizer.json от E5-small")
    args = parser.parse_args()
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    if not os.environ.get("DATABASE_URL") and not password:
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")

    try:
        scope, fragments = read_catalog(args.catalog)
        tokenizer = load_tokenizer(args.tokenizer)
        chunks = [
            (row["fragment_id"], index, text, size)
            for row in fragments
            for index, (text, size) in enumerate(split_fragment(row, tokenizer))
        ]
        if not chunks or any(not (1 <= chunk[3] <= TOKEN_LIMIT) for chunk in chunks):
            raise ValueError("Получен пустой набор чанков или превышен лимит токенов.")
        payload = json.dumps([fragments, chunks], ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        connection_args = (
            {"conninfo": os.environ["DATABASE_URL"]}
            if os.environ.get("DATABASE_URL")
            else {"host": "127.0.0.1", "port": 5433, "dbname": "content_revision",
                  "user": "crc", "password": password}
        )
        with psycopg.connect(connect_timeout=10, **connection_args) as connection:
            created = import_corpus(connection, scope, fragments, chunks, fingerprint)
    except (OSError, ValueError, KeyError, psycopg.Error) as error:
        parser.exit(1, f"Импорт не выполнен: {error}\n")

    status = "Загружено" if created else "Уже загружено"
    print(f"{status}: {scope[0]}, версия {scope[1]}, "
          f"фрагментов {len(fragments)}, чанков {len(chunks)}, "
          f"максимум {max(chunk[3] for chunk in chunks)} токенов.")


if __name__ == "__main__":
    main()
