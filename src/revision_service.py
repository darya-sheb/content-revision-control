"""Общий этап проверки результата модели перед показом методисту."""

import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

from patch_preview import PatchError, digest, prepare_preview
from verify_mapping import verify_preview
from pdf_mapping import MAPPING_ALGORITHM


def load_base(source, catalog, scope, baseline_dir, mapping_path, *, allow_legacy=False):
    """Проверяем неизменность исходника, каталога, PDF и карту той же версии."""
    baseline_dir = Path(baseline_dir)
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    if (mapping["document_id"], mapping["document_version"]) != scope:
        raise PatchError("Карта относится к другой версии документа.")
    if (mapping["source_sha256"] != digest(source)
            or (baseline_dir / "document.tex").read_bytes().decode("utf-8") != source):
        raise PatchError("Исходник не совпадает с базовой сборкой.")
    if mapping["pdf_sha256"] != sha256((baseline_dir / "document.pdf").read_bytes()).hexdigest():
        raise PatchError("PDF не совпадает с картой фрагментов.")
    if not (baseline_dir / "document.synctex.gz").is_file():
        raise PatchError("Отсутствует SyncTeX базовой версии.")
    entries = {x["fragment_id"]: x for x in catalog}
    if len(entries) != len(catalog) or set(entries) != set(mapping["fragments"]):
        raise PatchError("Каталог и карта содержат разные наборы ID.")
    if not allow_legacy and any(
            x.get("method") != MAPPING_ALGORITHM for x in mapping["fragments"].values()):
        raise PatchError("Карта построена прежним алгоритмом. Требуется пересоздать привязку.")
    previous_end = 0
    for x in sorted(catalog, key=lambda x: x["start_offset"]):
        if ((x["document_id"], x["document_version"]) != scope
                or not previous_end <= x["start_offset"] < x["end_offset"] <= len(source)
                or source[x["start_offset"]:x["end_offset"]] != x["latex"]
                or mapping["fragments"][x["fragment_id"]]["page"] != x["pdf_page"]):
            raise PatchError("Каталог не соответствует исходнику или карте.")
        previous_end = x["end_offset"]
    return mapping["fragments"]


def verify_selection(ids, mapping, *, require_verified=True):
    if not ids or len(ids) != len(set(ids)):
        raise PatchError("Нужны уникальные ID подтверждённых фрагментов.")
    for fid in ids:
        if fid not in mapping:
            raise PatchError(f"Фрагмент {fid} не найден в базовой версии.")
        if require_verified and mapping[fid]["status"] != "verified":
            raise PatchError(f"Фрагмент {fid} недоступен для правки: нет однозначной PDF-привязки.")


from telemetry import traced, generation, report_record, flush

@traced("patch-validation")
def finish_revision(record, source, catalog, targets, scope, mapping, baseline_dir,
                    output_dir, deadline, *, prepare=prepare_preview, verify=verify_preview):
    """Итоговая обработка одного ответа; ни исходник, ни БД не изменяются."""
    answer = record["answer"]
    record["approval_available"] = False  # До реализации хранения и публикации.
    record["review_status"] = "not_required"
    if record.get("technical_status") != "ok":
        record["review_status"] = "technical_failure"
        return
    if answer["outcome"] != "proposed_patch":
        return
    started = monotonic()
    try:
        selection = [x["fragment_id"] for x in targets]
        verify_selection(selection, mapping, require_verified=False)
        changed = [x["fragment_id"] for x in answer["patch"]["blocks"]]
        verify_selection(changed, mapping)
        request = json.loads(record["request"]["input"])
        if ((request["document_id"], request["document_version"]) != scope
                or request["target_fragment_ids"] != selection
                or {x["fragment_id"]: x["latex"] for x in request["targets"]} !=
                {x["fragment_id"]: x["latex"] for x in targets}):
            raise PatchError("Ответ относится к другому входу.")
        remaining = deadline - monotonic()
        if remaining <= 5:
            raise PatchError("Не осталось времени для сборки и проверки.")
        folder = Path(output_dir) / "preview"
        preview = prepare(
            source, {x["fragment_id"]: x for x in catalog}, selection,
            answer["patch"]["blocks"], folder, build_timeout=min(15, remaining - 5),
            baseline_dir=baseline_dir,
        )
        record["preview"] = preview
        if preview["status"] != "preview_ready":
            raise PatchError(preview.get("error", "Не удалось собрать предпросмотр."))
        args = (source, catalog, selection, answer["patch"]["blocks"], folder, mapping)
        checked = (verify(*args, deadline=deadline) if verify is verify_preview else verify(*args))
        if checked["status"] != "block_preview_verified" or not checked["block_mapping_verified"]:
            raise PatchError("Не удалось подтвердить привязку изменённых фрагментов.")
        if monotonic() > deadline:
            raise PatchError("Истёк общий дедлайн проверки.")
        (folder / "block-validation.json").write_text(
            json.dumps(checked, ensure_ascii=False, indent=2), encoding="utf-8")
        record["block_validation"] = checked
        record["review_status"] = "verified_preview"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        # Сырой результат оставляем для аудита, но не выдаём как готовый патч.
        record["model_answer"] = answer
        record["answer"] = {
            "outcome": "needs_human_decision", "reason_code": None,
            "explanation": "Автоматическая проверка патча не пройдена.",
            "patch": None, "sources": [],
            "next_action": "Проверьте исходное замечание и причину отказа вручную.",
            "corpus_queries": [],
        }
        record["technical_status"] = "patch_validation_failed"
        record["review_status"] = "rejected"
        record["validation_error"] = str(error)
    finally:
        record["validation_seconds"] = round(monotonic() - started, 3)
