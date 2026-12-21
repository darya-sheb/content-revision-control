"""Привязка фрагментов к строкам PDF. Неоднозначные области не разрешаем править."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import subprocess

import pymupdf

ANCHOR = re.compile(r"(?m)^\s*\\PdfAt\{(-?[\d.]+)\}\{(-?[\d.]+)\}\{")
EPS = 0.8


def anchors(text):
    return [(float(x), float(y)) for x, y in ANCHOR.findall(text)]


def pdf_lines(page):
    result = []
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES

    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            spans = line["spans"]
            chars = [c for span in spans for c in span["chars"]]
            text = "".join(c["c"] for c in chars)

            if text.strip():
                result.append({
                    "bbox": list(line["bbox"]),
                    "text": text,
                    "baselines": [span["origin"][1] for span in spans],
                    "chars": chars,
                })
    return result


def coordinate_owners(lines, entries):
    owners = [set() for _ in lines]
    incomplete = set()

    for item in entries:
        fid = item["fragment_id"]
        positions = anchors(item["latex"])

        if not positions:
            incomplete.add(fid)

        for x, y in positions:
            hits = [
                i for i, line in enumerate(lines)
                if any(
                    abs(c["origin"][0] - x) <= EPS
                    and abs(c["origin"][1] - y) <= EPS
                    for c in line.get("chars", [])
                )
            ]

            if not hits:
                hits = [
                    i for i, line in enumerate(lines)
                    if matches_anchor(line, x, y)
                ]

            if not hits:
                hits = [
                    i for i, line in enumerate(lines)
                    if any(
                        c["bbox"][0] - EPS <= x <= c["bbox"][2] + EPS
                        and c["bbox"][1] - EPS <= y <= c["bbox"][3] + EPS
                        for c in line.get("chars", [])
                    )
                ]

            if not hits:
                incomplete.add(fid)

            for i in hits:
                owners[i].add(fid)

    return owners, incomplete


def matches_anchor(line, x, y):
    left, _, right, _ = line["bbox"]
    return left - EPS <= x <= right + EPS and any(abs(base - y) <= EPS for base in line["baselines"])


def inverse_line(pdf_path, page, x, y):
    """Обратный SyncTeX: только однозначный результат из основного .tex."""
    command = ["synctex", "edit", "-o", f"{page}:{x:.3f}:{y:.3f}:{pdf_path}"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    inputs = re.findall(r"(?m)^Input:(.*)$", result.stdout)
    lines = re.findall(r"(?m)^Line:(\d+)$", result.stdout)
    if len(inputs) != 1 or len(lines) != 1 or Path(inputs[0]).name != pdf_path.with_suffix(".tex").name:
        return None
    return int(lines[0])


def synctex_owners(pdf_path, page, lines, entries):
    owners = []
    incomplete = set()
    for line in lines:
        x0, y0, x1, y1 = line["bbox"]
        y = (y0 + y1) / 2
        candidates = []
        for fraction in (0.15, 0.5, 0.85):
            number = inverse_line(pdf_path, page, x0 + fraction * (x1 - x0), y)
            ids = {item["fragment_id"] for item in entries
                   if number is not None and item["tex_line_start"] <= number <= item["tex_line_end"]}
            candidates.append(ids)
        union = set().union(*candidates)
        if len(union) != 1 or any(ids != union for ids in candidates):
            incomplete.update(union)
            owners.append(set())
        else:
            owners.append(union)
    return owners, incomplete


def map_page(pdf_path, page, entries, lines=None, probe_native=False):
    if lines is None:
        with pymupdf.open(pdf_path) as document:
            lines = pdf_lines(document[page - 1])
    if all(anchors(item["latex"]) for item in entries):
        owners, incomplete = coordinate_owners(lines, entries)
        method = "pdfat"
    elif probe_native and not any(anchors(item["latex"]) for item in entries):
        owners, incomplete = synctex_owners(pdf_path, page, lines, entries)
        method = "synctex"
    else:
        owners = [set() for _ in lines]
        incomplete = {item["fragment_id"] for item in entries}
        method = "native_or_mixed_unverified"
    regions = defaultdict(list)
    for i, ids in enumerate(owners):
        if len(ids) != 1:
            incomplete.update(ids)
            continue
        fid = next(iter(ids))
        regions[fid].append(i)

    # Соседние или неразмеченные строки не должны пересекаться с областью фрагмента.
    for fid, indices in regions.items():
        index_set = set(indices)
        for i in indices:
            rect = pymupdf.Rect(lines[i]["bbox"])
            for j, other in enumerate(lines):
                if j in index_set:
                    continue
                overlap = rect & pymupdf.Rect(other["bbox"])
                if overlap.width > 1 and overlap.height > 1:
                    incomplete.add(fid)
    mapped = {}
    for item in entries:
        fid = item["fragment_id"]
        indices = regions.get(fid, [])
        # SyncTeX указывает на строку исходника, но не гарантирует полноту блока.
        # Для нативных страниц пока сохраняем области только как кандидаты.
        verified = bool(indices) and fid not in incomplete and method == "pdfat"
        mapped[fid] = {
            "status": "verified" if verified else "unverified",
            "method": method,
            "page": page,
            "rects": [lines[i]["bbox"] for i in indices],
            "text": " ".join(" ".join(lines[i]["text"].split()) for i in indices),
        }
    return mapped, lines, owners


def build_mapping(pdf_path, entries, probe_native=False):
    pdf_path = Path(pdf_path).resolve()
    by_page = defaultdict(list)
    for item in entries:
        by_page[item["pdf_page"]].append(item)
    result = {}
    with pymupdf.open(pdf_path) as document:
        for page, items in sorted(by_page.items()):
            if not isinstance(page, int) or not 1 <= page <= len(document):
                continue
            mapped, _, _ = map_page(pdf_path, page, items, pdf_lines(document[page - 1]), probe_native)
            result.update(mapped)
    for item in entries:
        result.setdefault(item["fragment_id"], {"status": "unverified", "method": "no_page",
                                                 "page": item["pdf_page"], "rects": [], "text": ""})
    return result
