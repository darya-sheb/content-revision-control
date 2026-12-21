"""Области для отображения, отдельно от проверенных привязок для правки."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json

import pymupdf

from pdf_mapping import pdf_lines, inverse_line


@lru_cache(maxsize=128)
def display_candidates(pdf_path, page, pdf_mtime, catalog_mtime):
    """Найти приблизительные области через SyncTeX. Не меняет статус в БД."""
    path = Path(pdf_path)
    entries = [json.loads(line) for line in (path.parent / "fragments.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    entries = [x for x in entries if x["pdf_page"] == page]
    with pymupdf.open(path) as pdf:
        lines = pdf_lines(pdf[page - 1])
    result = defaultdict(list)
    if not entries:
        return {}
    # Для единственного фрагмента страницы можно показать все текстовые области,
    # но это всё ещё предварительная область, а не разрешение на правку.
    if len(entries) == 1:
        result[entries[0]["fragment_id"]] = [
            x["bbox"] for x in lines if not x["text"].strip().isdigit()]
        return dict(result)

    def owner(line):
        x0, y0, x1, y1 = line["bbox"]
        number = inverse_line(path, page, (x0+x1)/2, (y0+y1)/2)
        hits = [e["fragment_id"] for e in entries
                if number is not None and e["tex_line_start"] <= number <= e["tex_line_end"]]
        return hits[0] if len(hits) == 1 else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for line, fid in zip(lines, pool.map(owner, lines)):
            if fid:
                result[fid].append(line["bbox"])
    return dict(result)


def complete_display(pdf_path, page, rows):
    """Каждая строка каталога отдаётся в интерфейс. Проверенные данные не подменяем."""
    pdf_path = Path(pdf_path).resolve()
    candidates = {}
    if any(not data["rects"] for _, data, _ in rows):
        try:
            candidates = display_candidates(str(pdf_path), page, pdf_path.stat().st_mtime_ns,
                    (pdf_path.parent / "fragments.jsonl").stat().st_mtime_ns)
        except (OSError, ValueError, RuntimeError, KeyError):
            # Фрагмент всё равно будет виден в списке страницы.
            pass
    return [
        {"fragment_id": fid, "rects": data["rects"] or candidates.get(fid, []),
         "status": data["status"], "text": search_text or data.get("text") or "",
         "approximate": data["status"] != "verified"}
        for fid, data, search_text in rows
    ]
