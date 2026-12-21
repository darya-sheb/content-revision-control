"""Проверки черновика по областям затронутых фрагментов, без новой сборки."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pymupdf

from patch_preview import PatchError, apply_patch, digest
from pdf_mapping import map_page


def candidate_catalog(source, entries, edits):
    """Сдвигает диапазоны неизменённых блоков; сохраняет ID на этапе черновика."""
    replacements = {fid: (start, end, new) for start, end, new, fid, _ in edits}
    delta = 0
    result = []
    previous_end = 0
    for item in sorted(entries, key=lambda x: x["start_offset"]):
        start, end = item["start_offset"], item["end_offset"]
        if not previous_end <= start < end <= len(source) or source[start:end] != item["latex"]:
            raise PatchError("Каталог не соответствует базовому исходнику.")
        previous_end = end
        replacement = replacements.get(item["fragment_id"])
        text = replacement[2] if replacement else item["latex"]
        updated = dict(item, latex=text, start_offset=start + delta,
                       end_offset=start + delta + len(text))
        result.append(updated)
        delta += len(text) - (end - start)
    return result


def check_outside_lines(lines_before, owners_before, lines_after, owners_after, edited):
    def signature(lines, owners):
        # Неуверенно привязанные строки тоже проверяем как внешние.
        return Counter((tuple(round(v, 2) for v in line["bbox"]), line["text"])
                       for line, ids in zip(lines, owners)
                       if len(ids) != 1 or not ids <= edited)
    if signature(lines_before, owners_before) != signature(lines_after, owners_after):
        raise PatchError("Изменились PDF-строки вне подтверждённых изменённых фрагментов.")


def check_outside_pixels(before, after, rectangles=()):
    """Любые изменения растрового изображения за пределами областей — отказ."""
    if before.rect != after.rect:
        raise PatchError("Размер страницы изменился.")
    a = before.get_pixmap(matrix=pymupdf.Matrix(1, 1), colorspace=pymupdf.csGRAY, alpha=False)
    b = after.get_pixmap(matrix=pymupdf.Matrix(1, 1), colorspace=pymupdf.csGRAY, alpha=False)
    if (a.width, a.height) != (b.width, b.height):
        raise PatchError("Размер растра изменился.")
    if a.samples == b.samples:
        return False
    changed = np.frombuffer(a.samples, dtype=np.uint8).reshape(a.height, a.width) != np.frombuffer(
        b.samples, dtype=np.uint8).reshape(b.height, b.width)
    for rect in rectangles:
        # Малый запас для границ глифов/сглаживания при 72 dpi.
        x0, y0, x1, y1 = pymupdf.Rect(rect)
        left, top = max(0, int(np.floor(x0 - 1))), max(0, int(np.floor(y0 - 1)))
        right, bottom = min(a.width, int(np.ceil(x1 + 1))), min(a.height, int(np.ceil(y1 + 1)))
        changed[top:bottom, left:right] = False
    if changed.any():
        raise PatchError("Изменилось изображение PDF за пределами областей патча.")
    return True


from telemetry import traced, generation, report_record, flush

@traced("pdf-verification")
def verify_preview(source, entries, target_ids, blocks, preview, baseline_map):
    preview = Path(preview)
    base_tex = preview / "before/document.tex"
    after_tex = preview / "after/document.tex"
    base_pdf = preview / "before/document.pdf"
    after_pdf = preview / "after/document.pdf"
    candidate, edits = apply_patch(source, {x["fragment_id"]: x for x in entries}, target_ids, blocks)
    if base_tex.read_bytes().decode("utf-8") != source or after_tex.read_bytes().decode("utf-8") != candidate:
        raise PatchError("Файлы сборки не соответствуют проверяемому патчу.")
    new_entries = candidate_catalog(source, entries, edits)
    for item in new_entries:
        start, end = item["start_offset"], item["end_offset"]
        if candidate[start:end] != item["latex"]:
            raise PatchError("Ошибка диапазона кандидатного каталога.")
    changed_ids = {x[3] for x in edits}
    changed_pages = {x[4] for x in edits}
    text_growth = 0
    details = []
    # Изменившийся каталог нужен только для предпросмотра, в БД не пишем.
    with pymupdf.open(base_pdf) as before, pymupdf.open(after_pdf) as after:
        if len(before) != len(after):
            raise PatchError("Изменилось число страниц.")
        for page in range(1, len(before) + 1):
            old, new = before[page - 1], after[page - 1]
            rectangles = []
            if page in changed_pages:
                # Для каждой сборки заново извлекаем PDF-текст по её собственным областям.
                old_map, old_lines, old_owners = map_page(
                    base_pdf, page, [x for x in entries if x["pdf_page"] == page])
                new_map, new_lines, new_owners = map_page(
                    after_pdf, page, [x for x in new_entries if x["pdf_page"] == page])
                edited = {x[3] for x in edits if x[4] == page}
                for fid in sorted(edited):
                    a, b = old_map[fid], new_map[fid]
                    if a["status"] != "verified" or b["status"] != "verified":
                        raise PatchError(f"Неоднозначная привязка фрагмента {fid}.")
                    if baseline_map[fid] != a:
                        raise PatchError("Базовая привязка не воспроизводится.")
                    if a["text"] == b["text"]:
                        raise PatchError(f"Читаемый текст блока {fid} не изменился.")
                    growth = len(b["text"]) - len(a["text"])
                    text_growth += growth
                    rectangles.extend(a["rects"] + b["rects"])
                    details.append({"fragment_id": fid, "page": page, "before": a,
                                    "after": b, "growth": growth})
                check_outside_lines(old_lines, old_owners, new_lines, new_owners, edited)
            else:
                if old.get_text("text", sort=True) != new.get_text("text", sort=True):
                    raise PatchError(f"Изменился текст страницы вне патча: {page}.")
            image_changed = check_outside_pixels(old, new, rectangles)
            if page in changed_pages and not image_changed:
                raise PatchError(f"На странице {page} нет визуальной правки.")
    if text_growth > 300:
        raise PatchError(f"Прирост текста изменённых фрагментов {text_growth} > 300.")
    return {"status": "block_preview_verified", "block_mapping_verified": True,
            "block_text_growth": text_growth, "changed_fragments": details,
            "base_sha256": digest(source), "candidate_sha256": digest(candidate),
            "approval_available": False,
            "pdf_sha256": {"before": sha256(base_pdf.read_bytes()).hexdigest(),
                           "after": sha256(after_pdf.read_bytes()).hexdigest()}}
