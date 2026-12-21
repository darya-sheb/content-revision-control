"""Чтение подтверждённых фрагментов импортированной версии конспекта."""

from pathlib import Path


def load_targets(connection, source_path, document_id, document_version, fragment_ids, catalog):
    """Возвращает точный LaTeX выбранных блоков с проверкой импортированного каталога.

    catalog — записи fragments-v1.jsonl той же версии. Границы задаются символами
    Python, поэтому исходник читается без преобразования переносов.
    """
    if not fragment_ids or len(set(fragment_ids)) != len(fragment_ids):
        raise ValueError("Нужны уникальные ID выбранных фрагментов.")
    entries = {}
    for item in catalog:
        if (item["document_id"], item["document_version"]) != (document_id, document_version):
            raise ValueError("Каталог относится к другому документу или версии.")
        if item["fragment_id"] in entries:
            raise ValueError("В каталоге повторяются ID фрагментов.")
        entries[item["fragment_id"]] = item
    source = Path(source_path).read_bytes().decode("utf-8")
    rows = connection.execute(
        """
        SELECT fragment_id, start_offset, end_offset, order_index
        FROM retrieval_fragments
        WHERE document_id = %s AND document_version = %s
          AND fragment_id = ANY(%s::text[])
        """,
        (document_id, document_version, list(fragment_ids)),
    ).fetchall()
    by_id = {row[0]: row for row in rows}
    if len(by_id) != len(fragment_ids):
        raise ValueError("Часть фрагментов не найдена в выбранной версии.")
    result = []
    for fragment_id in fragment_ids:
        if fragment_id not in entries:
            raise ValueError("Фрагмент отсутствует в каталоге импорта.")
        _, start, end, order = by_id[fragment_id]
        item = entries[fragment_id]
        if (start, end, order) != (item["start_offset"], item["end_offset"], item["order"]):
            raise ValueError("Границы фрагмента в базе и каталоге различаются.")
        if start < 0 or end <= start or end > len(source) or source[start:end] != item["latex"]:
            raise ValueError("Исходник не совпадает с версией фрагмента.")
        result.append({"fragment_id": fragment_id, "latex": source[start:end], "order": order})
    return sorted(result, key=lambda item: item["order"])
