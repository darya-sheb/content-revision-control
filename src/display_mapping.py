"""Показывает сохранённую карту, без альтернативного алгоритма привязки."""
from pdf_mapping import MAPPING_ALGORITHM


def complete_display(pdf_path, page, rows):
    # Непривязанный фрагмент остаётся в списке, но не получает фиктивную область.
    result = []
    for fid, data, search_text in rows:
        current = data.get("method") == MAPPING_ALGORITHM
        result.append({
            "fragment_id": fid,
            "rects": data["rects"] if current else [],
            "status": data["status"] if current else "unverified",
            "text": search_text or data.get("text") or "",
            "approximate": not current or data["status"] != "verified",
        })
    return result
