"""Миграция производных PDF-карт всех версий. Тексты, PDF и индекс неизменны."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from job_queue import connect
from patch_preview import PatchError
from pdf_mapping import build_mapping, MAPPING_ALGORITHM
from revision_service import load_base
from revision_store import read_catalog, read_json, file_hash, copy_immutable


def remap(conn, *, apply=False):
    with conn.transaction():
        conn.execute("SELECT document_id FROM documents ORDER BY document_id FOR UPDATE").fetchall()
        if conn.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]:
            raise PatchError("Есть активные задания. Дождитесь завершения и остановите worker.")
        if conn.execute("""
            SELECT count(*) FROM patch_revisions p
            JOIN change_requests r ON r.request_id=p.request_id
            JOIN documents d ON d.document_id=r.document_id AND d.current_version=r.base_version
            WHERE p.status='verified_preview'
        """).fetchone()[0]:
            raise PatchError("Есть ожидающие решения текущие патчи. Закройте их перед миграцией.")
        rows = conn.execute("""
            SELECT document_id,document_version,source_sha256,pdf_sha256,artifact_dir
            FROM document_versions WHERE version_status='ready'
            ORDER BY document_id,document_version
        """).fetchall()
        if not rows:
            raise PatchError("В БД нет зарегистрированных версий.")
        for doc, version, source_hash, pdf_hash, path in rows:
            scope = (doc, version)
            folder = Path(path)
            source = (folder / "document.tex").read_bytes().decode("utf-8")
            catalog = read_catalog(folder / "fragments.jsonl")
            if file_hash(folder / "document.tex") != source_hash or file_hash(folder / "document.pdf") != pdf_hash:
                raise PatchError(f"Хэш артефакта не совпадает: {scope}")
            old = load_base(source, catalog, scope, folder,
                            folder / "fragment-map.json", allow_legacy=True)
            stored = dict(conn.execute("""
                SELECT fragment_id,mapping FROM fragment_versions
                WHERE document_id=%s AND document_version=%s
            """, scope).fetchall())
            if stored != old:
                raise PatchError(f"Карта БД отличается от сохранённого файла: {scope}")
            if all(x.get("method") == MAPPING_ALGORITHM for x in old.values()):
                print(scope, "already migrated", flush=True)
                continue
            mapping = build_mapping(folder / "document.pdf", catalog)
            counts = dict(Counter(x["status"] for x in mapping.values()))
            if not counts.get("verified"):
                raise PatchError(f"Ни одного подтверждённого блока: {scope}")
            print(scope, "before", dict(Counter(x["status"] for x in old.values())),
                  "after", counts, flush=True)
            if not apply:
                continue

            manifest = read_json(folder / "fragment-map.json")
            manifest.update(fragments=mapping, counts=counts)
            manifest.pop("mapping_seconds", None)
            dest = folder.with_name(folder.name + "-" + MAPPING_ALGORITHM)
            with TemporaryDirectory() as tmp:
                new_map = Path(tmp) / "fragment-map.json"
                new_map.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True),
                                   encoding="utf-8")
                copy_immutable(dest, {
                    **{name: folder / name for name in ("document.tex", "document.pdf",
                                                       "document.synctex.gz", "fragments.jsonl")},
                    "fragment-map.json": new_map,
                })
            load_base(source, catalog, scope, dest, dest / "fragment-map.json")
            with conn.cursor() as cur:
                cur.executemany("""
                    UPDATE fragment_versions SET mapping_status=%s, mapping=%s
                    WHERE document_id=%s AND document_version=%s AND fragment_id=%s
                """, [(x["status"], Jsonb(x), *scope, fid) for fid, x in mapping.items()])
            conn.execute("""
                UPDATE document_versions SET artifact_dir=%s
                WHERE document_id=%s AND document_version=%s
            """, (str(dest), *scope))
    print("Migration completed." if apply else "Dry run: no database changes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with connect() as conn:
        remap(conn, apply=args.apply)


if __name__ == "__main__":
    main()
