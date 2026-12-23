"""Проверки черновика по областям затронутых фрагментов, без новой сборки."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic
import re

import numpy as np
import pymupdf

from patch_preview import PatchError, apply_patch, digest
from pdf_mapping import tagged_pages, MAPPING_ALGORITHM, readable, raster_signature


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


# PDF coordinates are measured in points. Only the geometry comparison
# permits numerical noise; the masked raster and text must still match exactly.
GLYPH_COORD_TOLERANCE_PT = 0.02


def check_outside_lines(lines_before, owners_before, lines_after, owners_after, edited):
    def signature(lines, owners):
        # Неуверенно привязанные глифы тоже считаем внешними.
        groups = {}
        for line, ids in zip(lines, owners):
            if len(ids) == 1 and ids <= edited:
                continue
            key = (line["text"], line.get("font"))
            geometry = (*line["bbox"], *line.get("origin", []))
            groups.setdefault(key, Counter())[geometry] += 1
        return groups

    def reject():
        raise PatchError("Изменились PDF-глифы вне подтверждённых изменённых фрагментов.")

    old = signature(lines_before, owners_before)
    new = signature(lines_after, owners_after)
    if old.keys() != new.keys():
        reject()
    for key in old:
        # Сначала исключаем точные совпадения, включая повторные глифы.
        missing = list((old[key] - new[key]).elements())
        added = list((new[key] - old[key]).elements())
        if len(missing) != len(added):
            reject()
        # Для оставшихся глифов ищем взаимно однозначное соответствие.
        # Сравнение абсолютной разницы не зависит от границы округления.
        candidates = [
            [j for j, after in enumerate(added)
             if len(before) == len(after)
             and all(abs(a - b) <= GLYPH_COORD_TOLERANCE_PT
                     for a, b in zip(before, after))]
            for before in missing
        ]
        matches = {}

        def match(i, visited):
            for j in candidates[i]:
                if j in visited:
                    continue
                visited.add(j)
                if j not in matches or match(matches[j], visited):
                    matches[j] = i
                    return True
            return False

        for i in sorted(range(len(missing)), key=lambda i: len(candidates[i])):
            if not match(i, set()):
                reject()


def check_page_bounds(before, after):
    """Не допускаем новых глифов за границей видимой страницы.

    get_texttrace сохраняет полные bbox, в отличие от обрезанных rects карты.
    Уже существующие выходы за границу можно сохранить или устранить.
    """
    if before.rect != after.rect or before.rotation != after.rotation:
        raise PatchError("Размер или поворот страницы изменился.")

    def overflow(page):
        bounds = page.rect * page.derotation_matrix
        tol = GLYPH_COORD_TOLERANCE_PT
        groups = {}
        for span in page.get_texttrace():
            for code, _, origin, bbox in span["chars"]:
                if chr(code).isspace():
                    continue
                x0, y0, x1, y1 = bbox
                if (x0 < bounds.x0 - tol or y0 < bounds.y0 - tol
                        or x1 > bounds.x1 + tol or y1 > bounds.y1 + tol):
                    key = (code, span["font"])
                    groups.setdefault(key, Counter())[(*bbox, *origin)] += 1
        return groups

    old, new = overflow(before), overflow(after)
    for key, counts in new.items():
        previous = old.get(key, Counter())
        added = list((counts - previous).elements())
        available = list((previous - counts).elements())
        # Сопоставление один к одному: старый глиф нельзя учесть дважды.
        candidates = [
            [j for j, a in enumerate(available)
             if all(abs(x - y) <= GLYPH_COORD_TOLERANCE_PT
                    for x, y in zip(b, a))]
            for b in added
        ]
        matches = {}

        def match(i, visited):
            for j in candidates[i]:
                if j in visited:
                    continue
                visited.add(j)
                if j not in matches or match(matches[j], visited):
                    matches[j] = i
                    return True
            return False

        for i in sorted(range(len(added)), key=lambda i: len(candidates[i])):
            if not match(i, set()):
                raise PatchError(
                    f"Новый PDF-глиф выходит за границу страницы: {after.number + 1}."
                )


def check_outside_pixels(before, after, rectangles=()):
    """Любые изменения растрового изображения за пределами областей — отказ."""
    if before.rect != after.rect:
        raise PatchError("Размер страницы изменился.")
    a = before.get_pixmap(matrix=pymupdf.Matrix(1, 1), colorspace=pymupdf.csRGB, alpha=False)
    b = after.get_pixmap(matrix=pymupdf.Matrix(1, 1), colorspace=pymupdf.csRGB, alpha=False)
    if (a.width, a.height) != (b.width, b.height):
        raise PatchError("Размер растра изменился.")
    if a.samples == b.samples:
        return False
    changed = (np.frombuffer(a.samples, dtype=np.uint8).reshape(a.height, a.width, 3)
               != np.frombuffer(b.samples, dtype=np.uint8).reshape(b.height, b.width, 3)).any(axis=2)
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
def verify_preview(source, entries, target_ids, blocks, preview, baseline_map, *, deadline=None):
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
    if any(baseline_map[fid].get("method") != MAPPING_ALGORITHM for fid in changed_ids):
        raise PatchError("Базовая карта построена другим алгоритмом.")
    old_outside, new_outside = {}, {}
    old_tagged = tagged_pages(base_pdf, entries, changed_pages, deadline=deadline,
                              hidden_ids=changed_ids, outside=old_outside)
    new_tagged = tagged_pages(after_pdf, new_entries, changed_pages, deadline=deadline,
                              hidden_ids=changed_ids, outside=new_outside)
    if not changed_pages <= (old_tagged.keys() & new_tagged.keys()):
        raise PatchError("Не воспроизводится привязка с диагностическими метками.")
    if old_outside.keys() != changed_pages or new_outside.keys() != changed_pages:
        raise PatchError("Не проверены скрытые слои изменённых страниц.")
    text_growth = 0
    details = []
    # Изменившийся каталог нужен только для предпросмотра, в БД не пишем.
    with pymupdf.open(base_pdf) as before, pymupdf.open(after_pdf) as after:
        if len(before) != len(after):
            raise PatchError("Изменилось число страниц.")
        for page in range(1, len(before) + 1):
            if deadline is not None and monotonic() >= deadline:
                raise PatchError("Истёк дедлайн проверки PDF.")
            old, new = before[page - 1], after[page - 1]
            if page in changed_pages:
                check_page_bounds(old, new)
                # Для каждой сборки заново извлекаем PDF-текст по её собственным областям.
                old_map, old_lines, old_owners = old_tagged[page]
                new_map, new_lines, new_owners = new_tagged[page]
                edited = {x[3] for x in edits if x[4] == page}
                for fid in sorted(edited):
                    a, b = old_map[fid], new_map[fid]
                    if a["status"] != "verified" or b["status"] != "verified":
                        raise PatchError(f"Неоднозначная привязка фрагмента {fid}.")
                    if baseline_map[fid] != a:
                        raise PatchError("Базовая привязка не воспроизводится.")
                    if a["text"] == b["text"]:
                        raise PatchError(f"Читаемый текст блока {fid} не изменился.")
                    details.append({"fragment_id": fid, "page": page, "before": a,
                                    "after": b})
                if old_outside[page] != new_outside[page]:
                    raise PatchError(f"Изменилось отображение вне целевых слоёв: {page}.")
                check_outside_lines(old_lines, old_owners, new_lines, new_owners, edited)
                # Вне целевых слоёв текст и изображение неизменны, поэтому
                # прирост читаемого текста измеряем на исходной странице.
                if readable(old) == readable(new):
                    raise PatchError(f"Читаемый текст страницы {page} не изменился.")
                text_growth += len(readable(new)) - len(readable(old))
                if raster_signature(old) == raster_signature(new):
                    raise PatchError(f"На странице {page} нет визуальной правки.")
            else:
                if old.get_text("text", sort=True) != new.get_text("text", sort=True):
                    raise PatchError(f"Изменился текст страницы вне патча: {page}.")
                check_outside_pixels(old, new)
    if text_growth > 300:
        raise PatchError(f"Прирост текста изменённых фрагментов {text_growth} > 300.")
    return {"status": "block_preview_verified", "block_mapping_verified": True,
            "mapping_algorithm": MAPPING_ALGORITHM,
            "block_text_growth": text_growth, "growth_basis": "readable_page_delta_after_outside_check",
            "changed_fragments": details,
            "base_sha256": digest(source), "candidate_sha256": digest(candidate),
            "approval_available": False,
            "pdf_sha256": {"before": sha256(base_pdf.read_bytes()).hexdigest(),
                           "after": sha256(after_pdf.read_bytes()).hexdigest()}}
