"""Строит карту PDF версии 1 и проверяет уже собранный черновик."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from patch_preview import PatchError, digest
from pdf_mapping import build_mapping
from verify_mapping import verify_preview

SCOPE = ("matcompbook_corpus", 1)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-native", action="store_true",
                        help="Дополнительно собрать непроверенные кандидаты через SyncTeX")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Выходная папка уже существует.")
    args.out.mkdir(parents=True)
    started = monotonic()
    report = {"status": "rejected", "approval_available": False}
    try:
        result = json.loads(args.result.read_text(encoding="utf-8"))
        preview_record = json.loads((args.preview / "validation.json").read_text(encoding="utf-8"))
        if result.get("technical_status") != "ok" or result["answer"]["outcome"] != "proposed_patch":
            raise PatchError("Нет корректного предложения патча.")
        request = json.loads(result["request"]["input"])
        if (request["document_id"], request["document_version"]) != SCOPE:
            raise PatchError("Запрос относится к другой версии.")
        if preview_record["status"] != "preview_ready":
            raise PatchError("Нет успешного предпросмотра.")
        source = Path("data/matcompbook_corpus.tex").read_bytes().decode("utf-8")
        if digest(source) != preview_record["base_sha256"]:
            raise PatchError("Базовый исходник изменился после сборки.")
        if (args.preview / "before/document.tex").read_bytes().decode("utf-8") != source:
            raise PatchError("Исходник сборки не совпадает с базовой версией.")
        entries = [json.loads(line) for line in Path("fragments-v1.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if len({x["fragment_id"] for x in entries}) != len(entries):
            raise PatchError("Повтор ID в каталоге.")
        if any((x["document_id"], x["document_version"]) != SCOPE
               or not 0 <= x["start_offset"] < x["end_offset"] <= len(source)
               or source[x["start_offset"]:x["end_offset"]] != x["latex"] for x in entries):
            raise PatchError("Каталог не соответствует базовой версии.")
        print("Строю карту фрагментов исходного PDF.", flush=True)
        pdf_path = args.preview / "before/document.pdf"
        mapping_started = monotonic()
        mapping = build_mapping(pdf_path, entries, args.probe_native)
        mapping_seconds = round(monotonic() - mapping_started, 3)
        counts = dict(Counter(value["status"] for value in mapping.values()))
        write_json(args.out / "fragment-map-v1.json", {
            "document_id": SCOPE[0], "document_version": SCOPE[1],
            "source_sha256": digest(source), "pdf_sha256": sha256(pdf_path.read_bytes()).hexdigest(),
            "mapping_seconds": mapping_seconds, "counts": counts, "fragments": mapping,
        })
        print("Привязка:", counts, "Время (с):", mapping_seconds, flush=True)
        print("Проверяю области изменённых фрагментов.", flush=True)
        verify_started = monotonic()
        report = verify_preview(source, entries, request["target_fragment_ids"],
                                result["answer"]["patch"]["blocks"], args.preview, mapping)
        report["verification_seconds"] = round(monotonic() - verify_started, 3)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        report["error"] = str(error)
    report["elapsed_seconds"] = round(monotonic() - started, 3)
    write_json(args.out / "block-validation.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "changed_fragments"},
                     ensure_ascii=False, indent=2))
    if report["status"] != "block_preview_verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
