"""Вспомогательная сборка PDF с метками исходных фрагментов."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unicodedata import category

import pymupdf

from patch_preview import build_pdf
from patch_preview import PatchError

MAPPING_ALGORITHM = "tagged-v4"

def instrument(source, entries):
    ordered = sorted(entries, key=lambda x: x['start_offset'])
    if len({e["fragment_id"] for e in ordered}) != len(ordered):
        raise PatchError("Повтор ID в каталоге.")
    if any(a["end_offset"] > b["start_offset"] for a, b in zip(ordered, ordered[1:])):
        raise PatchError("Пересекающиеся диапазоны фрагментов.")
    labels = {f'CRC{i:04d}': e['fragment_id'] for i, e in enumerate(ordered)}
    preamble = [r'\def\CRCProperties{}', r'\def\CRCOCGs{}']
    for label in labels:
        preamble.extend([
            rf'\immediate\pdfobj{{<< /Type /OCG /Name ({label}) >>}}',
            rf'\xdef\CRCProperties{{\CRCProperties /{label} \the\pdflastobj\space 0 R }}',
            r'\xdef\CRCOCGs{\CRCOCGs \the\pdflastobj\space 0 R }',
        ])
    preamble.extend([
        r'\edef\CRCInstall{\noexpand\pdfpageresources{/Properties << \CRCProperties >>}'
        r'\noexpand\pdfcatalog{/OCProperties << /OCGs [\CRCOCGs] /D << /ON [\CRCOCGs] >> >>}}',
        r'\CRCInstall',
    ])
    pos = source.index(r'\begin{document}')
    parts = [source[:pos], '\n'.join(preamble), '\n']
    for label, e in zip(labels, ordered):
        a, b = e['start_offset'], e['end_offset']
        if not pos <= a < b <= len(source) or source[a:b] != e['latex']:
            raise ValueError(f'Invalid source range: {e["fragment_id"]}')
        parts.append(source[pos:a])
        parts.append(rf'\pdfliteral direct{{/OC /{label} BDC}}')
        parts.append(source[a:b])
        # A trailing comment without newline would hide the closing marker.
        last = source[a:b].split('\n')[-1]
        if '%' in last:
            parts.append('\n')
        parts.append(r'\pdfliteral direct{EMC}')
        pos = b
    parts.append(source[pos:])
    return ''.join(parts), labels


def signature(page, excluded_layers=()):
    def point(values):
        return tuple(round(v, 3) for v in values)
    return Counter((c[0], s['font'], point(c[2]), point(c[3]))
                   for s in page.get_texttrace() if s.get("layer") not in excluded_layers
                   for c in s['chars'])


def readable(page):
    return " ".join(page.get_text("text", sort=True).split())


def raster_signature(page):
    pix = page.get_pixmap(colorspace=pymupdf.csRGB, alpha=False)
    return (tuple(page.rect), pix.width, pix.height, sha256(pix.samples).hexdigest())


def span_text(span):
    """Восстанавливает межсловные пробелы, которые TeX задаёт сдвигом."""
    result = []
    previous = None
    dx, dy = span.get("dir", (1.0, 0.0))
    space = float(span.get("spacewidth", 0) or span.get("size", 10) / 3)
    threshold = max(0.5, space * 0.5)
    for code, _, origin, bbox in span["chars"]:
        char = chr(code)
        if char.isspace():
            result.append(" ")
            previous = None
            continue
        # Акценты и variation selectors не самостоятельные слова.
        if category(char).startswith("M"):
            result.append(char)
            continue
        if previous is not None:
            old_origin, old_box = previous
            old_along = max(x*dx + y*dy for x in (old_box[0], old_box[2])
                            for y in (old_box[1], old_box[3]))
            along = origin[0]*dx + origin[1]*dy
            across = -(origin[0]-old_origin[0])*dy + (origin[1]-old_origin[1])*dx
            if abs(across) > 0.8 or along - old_along >= threshold:
                result.append(" ")
        result.append(char)
        previous = (origin, bbox)
    return "".join(result)


def page_details(original, tagged, entries, labels, seen_pages):
    """Привязка только из маркированных PDF-глифов, без догадок по координатам."""
    if (original.rect != tagged.rect or signature(original) != signature(tagged)
            or raster_signature(original) != raster_signature(tagged)):
        return None
    ids = {e["fragment_id"] for e in entries}
    texts = defaultdict(list)
    regions = defaultdict(list)
    rows, owners = [], []
    for span in tagged.get_texttrace():
        fid = labels.get(span.get("layer"))
        if fid is not None and fid not in ids:
            return None
        chars = span["chars"]
        value = span_text(span)
        if not value.strip():
            continue
        # Сохраняем даже составные акценты с нулевой шириной. Они участвуют
        # в проверке внешнего текста, независимо от того, как rawdict их объединяет.
        for code, gid, origin, bbox in chars:
            if chr(code).isspace():
                continue
            rows.append({"text": chr(code), "bbox": list(bbox),
                         "font": span["font"], "origin": list(origin)})
            owners.append({fid} if fid is not None else set())
        texts[fid].append(value)
        # Один trace-span может охватывать несколько строк. Не обводим
        # одним прямоугольником всё пространство между ними.
        rect = None
        previous_y = None
        for _, _, origin, bbox in chars:
            box = pymupdf.Rect(bbox) & original.rect
            if box.is_empty:
                continue
            if (rect is not None and abs(origin[1] - previous_y) <= 0.8
                    and box.x0 <= rect.x1 + 2 and box.x1 >= rect.x0 - 2):
                rect |= box
            else:
                if rect is not None:
                    regions[fid].append(list(rect))
                rect = box
            previous_y = origin[1]
        if rect is not None:
            regions[fid].append(list(rect))

    result = {}
    for e in entries:
        fid = e["fragment_id"]
        rects = regions[fid]
        valid = bool(rects) and seen_pages[fid] == {original.number + 1}
        # Геометрическая неоднозначность запрещает автоматическую правку.
        for r in rects:
            for other, other_runs in regions.items():
                if other == fid:
                    continue
                for candidate in other_runs:
                    overlap = pymupdf.Rect(r) & pymupdf.Rect(candidate)
                    if overlap.width > 1 and overlap.height > 1:
                        valid = False
                        break
        result[fid] = {
            "status": "verified" if valid else "unverified",
            "method": MAPPING_ALGORITHM,
            "page": original.number + 1,
            "rects": rects,
            # Это извлечённая последовательность глифов, а не мера прироста.
            "text": " ".join(" ".join(t.split()) for t in texts[fid]),
        }
    return result, rows, owners


def outside_signatures(document, labels, hidden_ids, pages):
    """Скрываем только целевые OCG; сверяем, что остальные глифы не исчезли."""
    hidden_names = {name for name, fid in labels.items() if fid in hidden_ids}
    ocgs = document.get_ocgs()
    found = {value["name"] for value in ocgs.values() if value["name"] in hidden_names}
    if found != hidden_names or len(hidden_names) != len(hidden_ids):
        raise PatchError("Не найден слой изменяемого фрагмента.")
    expected = {i: signature(document[i-1], hidden_names) for i in pages}
    on = [xref for xref, value in ocgs.items()
          if value["on"] and value["name"] not in hidden_names]
    off = [xref for xref in ocgs if xref not in on]
    document.set_layer(-1, on=on, off=off)
    # Открытие свежего объекта обязательно: MuPDF кэширует видимость OCG.
    with pymupdf.open(stream=document.tobytes(), filetype="pdf") as masked:
        result = {}
        for i in pages:
            page = masked[i-1]
            if signature(page) != expected[i]:
                raise PatchError("Скрытие целевого слоя изменило чужие глифы.")
            result[i] = (raster_signature(page), readable(page))
        return result


def tagged_pages(pdf_path, entries, pages=None, *, timeout=15, deadline=None,
                 hidden_ids=None, outside=None):
    """Диагностическая сборка, перенос меток только на идентичные страницы."""
    pdf_path = Path(pdf_path).resolve()
    source = pdf_path.with_suffix(".tex").read_bytes().decode("utf-8")
    tagged, labels = instrument(source, entries)
    by_page = defaultdict(list)
    for e in entries:
        by_page[e["pdf_page"]].append(e)
    selected = set(by_page) if pages is None else set(pages)
    selected = {i for i in selected if isinstance(i, int) and i > 0}

    def remaining():
        if deadline is None:
            return timeout
        seconds = min(timeout, deadline - monotonic())
        if seconds <= 0:
            raise PatchError("Истёк дедлайн привязки.")
        return seconds
    with TemporaryDirectory(prefix="crc-tagged-") as tmp:
        candidate, _ = build_pdf(tagged, Path(tmp) / "build", remaining())
        with pymupdf.open(pdf_path) as old, pymupdf.open(candidate) as new:
            if len(old) != len(new):
                return {}
            if not set(labels) <= {g["name"] for g in new.get_ocgs().values()}:
                return {}
            seen_pages = defaultdict(set)
            for i, page in enumerate(new, 1):
                remaining()
                for s in page.get_texttrace():
                    fid = labels.get(s.get("layer"))
                    if fid is not None and any(not chr(c[0]).isspace() for c in s["chars"]):
                        seen_pages[fid].add(i)
            result = {}
            for i in sorted(selected):
                remaining()
                if i not in by_page or not isinstance(i, int) or not 1 <= i <= len(old):
                    continue
                mapped = page_details(old[i-1], new[i-1], by_page[i], labels, seen_pages)
                if mapped is not None:
                    result[i] = mapped
            if hidden_ids is not None:
                if outside is None:
                    raise ValueError("Не передано хранилище результатов скрытия слоёв.")
                remaining()
                if set(selected) <= result.keys():
                    outside.update(outside_signatures(new, labels, set(hidden_ids), selected))
                remaining()
            return result


def build_mapping(pdf_path, entries):
    """Единственный алгоритм: отсутствие точной привязки не разрешает правку."""
    entries = list(entries)
    pages = tagged_pages(pdf_path, entries)
    result = {}
    for mapped, _, _ in pages.values():
        result.update(mapped)
    for e in entries:
        result.setdefault(e["fragment_id"], {
            "status": "unverified",
            "method": MAPPING_ALGORITHM,
            "page": e["pdf_page"],
            "rects": [],
            "text": "",
        })
    return result
