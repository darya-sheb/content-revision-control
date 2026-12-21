"""Подготовка черновика патча, сборка PDF и предварительные проверки."""

import difflib
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import subprocess
from time import monotonic

import pymupdf as fitz
import shutil

MAX_GROWTH = 300

# Дополнительный фильтр для локальной отладки, НЕ песочница TeX.
BLOCKED = re.compile(
    r"\\(?:input|include|includegraphics|usepackage|documentclass|RequirePackage|"
    r"openin|openout|read|write|immediate|closein|closeout|special|directlua|"
    r"catcode|mathcode|lccode|uccode|endlinechar|escapechar|csname|"
    r"def|edef|xdef|gdef|let|futurelet|newcommand|renewcommand|providecommand|"
    r"scantokens|everyjob|everypar|shipout|dump|pdfobj|pdfxform|pdfliteral|"
    r"pdfcatalog|pdfannot|pdfstartlink|pdfextension|write18)(?![A-Za-z@])"
)


class PatchError(ValueError):
    pass


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def check_local_build(before, after):
    glyph = re.compile(
        r"\\PdfAt\{-?\d+(?:\.\d+)?\}"
        r"\{-?\d+(?:\.\d+)?\}"
        r"\{(\\csname PdfFont[A-Za-z0-9]+\\endcsname"
        r" \\char\d{1,3}\\relax ?)\}%?"
    )

    allowed_glyphs = {
        match.group(1)
        for line in before.splitlines()
        if (match := glyph.fullmatch(line.strip()))
    }

    for line in difflib.ndiff(before.splitlines(), after.splitlines()):
        if not line.startswith("+ "):
            continue

        new = line[2:]
        match = glyph.fullmatch(new.strip())

        if match and match.group(1) in allowed_glyphs:
            continue

        if (
            BLOCKED.search(new)
            or "^^" in new
            or re.search(r"\\(?:begin|end)\s*\{document\}", new)
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", new)
        ):
            raise PatchError(
                "Небезопасная или неподдерживаемая команда в изменённой строке."
            )


def apply_patch(source, entries, target_ids, blocks):
    """Проверяет все замены до изменения исходника; диапазоны относятся к базовой версии."""
    if not target_ids or len(set(target_ids)) != len(target_ids):
        raise PatchError("Нет подтверждённых ID или есть повторы.")
    if not blocks:
        raise PatchError("Пустой патч.")
    allowed = set(target_ids)
    ranges = []
    for fid in target_ids:
        if fid not in entries:
            raise PatchError(f"Неизвестный целевой ID {fid}.")
        item = entries[fid]
        start, end = item["start_offset"], item["end_offset"]
        if not 0 <= start < end <= len(source) or source[start:end] != item["latex"]:
            raise PatchError(f"Границы или исходный LaTeX не совпадают: {fid}.")
        ranges.append((start, end))
    for (_, end), (start, _) in zip(sorted(ranges), sorted(ranges)[1:]):
        if end > start:
            raise PatchError("Подтверждённые диапазоны пересекаются.")
    edits = []
    used = set()
    for block in blocks:
        fid = block["fragment_id"]
        if fid not in allowed or fid in used:
            raise PatchError(f"Недопустимый или повторный ID в патче: {fid}.")
        used.add(fid)
        item = entries[fid]
        before = item["latex"]
        after = block["new_text"]
        if not isinstance(after, str) or not after.strip():
            raise PatchError("Пустой new_text.")
        # Граница следующего блока не должна стать частью комментария LaTeX.
        newline = re.search(r"(?:\r?\n)+$", before)
        if newline:
            after = after.rstrip("\r\n") + newline.group(0)
        if after.strip() == before.strip():
            raise PatchError(f"Блок {fid} не изменён.")
        check_local_build(before, after)
        page = item.get("pdf_page")
        if type(page) is not int or page < 1:
            raise PatchError(f"Не определена страница фрагмента {fid}.")
        edits.append((item["start_offset"], item["end_offset"], after, fid, page))
    result = source
    for start, end, after, _, _ in sorted(edits, reverse=True):
        result = result[:start] + after + result[end:]
    return result, edits


from telemetry import traced, generation, report_record, flush

@traced("latex-build")
def build_pdf(source, directory, timeout):
    """Одна полная сборка; при таймауте убиваем группу процессов latexmk."""
    directory.mkdir(parents=True, exist_ok=False)
    tex = directory / "document.tex"
    tex.write_bytes(source.encode("utf-8"))
    command = [
        "latexmk", "-norc", "-pdf",
        "-pdflatex=pdflatex -no-shell-escape %O %S",
        "-interaction=nonstopmode", "-halt-on-error", "-synctex=1", tex.name,
    ]
    # Не передаём ключ API, пароль БД и другие переменные приложения.
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "HOME") if k in os.environ}
    env.update(openin_any="p", openout_any="p", TEXMFOUTPUT=str(directory.resolve()))
    started = monotonic()
    with (directory / "build.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=directory, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise PatchError(f"Таймаут сборки ({timeout} с). См. {directory / 'build.log'}.")
    pdf = directory / "document.pdf"
    if code != 0 or not pdf.is_file() or not (directory / "document.synctex.gz").is_file():
        raise PatchError(f"Не собран PDF или SyncTeX. См. {directory / 'build.log'}.")
    return pdf, round(monotonic() - started, 3)


def readable(page):
    return " ".join(page.get_text("text", sort=True).split())


def raster_digest(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(1, 1), colorspace=fitz.csGRAY, alpha=False)
    return sha256(pix.samples).hexdigest()


def compare_pdfs(before_path, after_path, pages, directory):
    """Проверка на уровне страниц (не заменяет точную привязку блока через SyncTeX)."""
    started = monotonic()
    with fitz.open(before_path) as before, fitz.open(after_path) as after:
        if len(before) != len(after):
            raise PatchError(f"Число страниц изменилось: {len(before)} -> {len(after)}.")
        if not pages or min(pages) < 1 or max(pages) > len(before):
            raise PatchError("Неверный номер страницы фрагмента.")
        changed_pages = []
        text_pages = []
        before_count = after_count = 0
        for i in range(len(before)):
            old, new = before[i], after[i]
            page = i + 1
            if old.rect != new.rect:
                raise PatchError(f"Изменился размер страницы {page}.")
            old_text, new_text = readable(old), readable(new)
            image_changed = raster_digest(old) != raster_digest(new)
            if image_changed or old_text != new_text:
                changed_pages.append(page)
                if page not in pages:
                    raise PatchError(f"Изменилось отображение вне страниц патча: {page}.")
            if page in pages:
                before_count += len(old_text)
                after_count += len(new_text)
                if old_text != new_text:
                    text_pages.append(page)
                if image_changed:
                    for name, pdf_page in (("before", old), ("after", new)):
                        pix = pdf_page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                        pix.save(directory / f"{name}-page-{page:03d}.png")
                (directory / f"page-{page:03d}.diff").write_text(
                    "\n".join(difflib.unified_diff(
                        old_text.split(), new_text.split(), fromfile="before", tofile="after",
                        lineterm=""
                    )) + "\n", encoding="utf-8"
                )
        if not changed_pages or not text_pages:
            raise PatchError("Не удалось подтвердить изменение видимого читаемого текста PDF.")
        growth = after_count - before_count
        if growth > MAX_GROWTH:
            raise PatchError(f"Предварительный прирост текста страниц {growth} > {MAX_GROWTH}.")
        return {
            "page_count": len(before), "changed_pages": changed_pages,
            "text_changed_pages": text_pages, "page_text_growth": growth,
            "comparison_seconds": round(monotonic() - started, 3),
            "block_mapping_verified": False,
        }


def prepare_preview(source, entries, target_ids, blocks, directory, *, build_timeout=15, baseline_dir=None):
    """Генерирует файлы предпросмотра без публикации или изменения БД."""
    directory.mkdir(parents=True, exist_ok=False)
    report = {"status": "rejected", "base_sha256": digest(source),
              "target_fragment_ids": target_ids, "approval_available": False}
    started = monotonic()
    try:
        updated, edits = apply_patch(source, entries, target_ids, blocks)
        report["candidate_sha256"] = digest(updated)
        report["changed_fragment_ids"] = [x[3] for x in edits]
        report["checks"] = {"source_ranges": True, "patch_scope": True}
        (directory / "patch.diff").write_text("".join(difflib.unified_diff(
            source.splitlines(keepends=True), updated.splitlines(keepends=True),
            fromfile="base.tex", tofile="candidate.tex"
        )), encoding="utf-8")
        if baseline_dir is None:
            print("Собираю исходную версию.", flush=True)
            old_pdf, base_seconds = build_pdf(source, directory / "before", 120)
            report["baseline_build_seconds"] = base_seconds
        else:
            baseline_dir = Path(baseline_dir)
            if (baseline_dir / "document.tex").read_bytes().decode("utf-8") != source:
                raise PatchError("Кэш исходной сборки относится к другой версии.")
            before = directory / "before"
            before.mkdir()
            for name in ("document.tex", "document.pdf", "document.synctex.gz"):
                shutil.copyfile(baseline_dir / name, before / name)
            old_pdf = before / "document.pdf"
            report["baseline_build_seconds"] = 0
            report["baseline_reused"] = True
        print("Собираю копию с патчем.", flush=True)
        new_pdf, candidate_seconds = build_pdf(updated, directory / "after", build_timeout)
        report["candidate_build_seconds"] = candidate_seconds
        report["checks"]["pdf_build"] = True
        print("Сравниваю страницы PDF.", flush=True)
        report.update(compare_pdfs(old_pdf, new_pdf, {x[4] for x in edits}, directory))
        report["status"] = "preview_ready"
    except (OSError, ValueError, RuntimeError) as error:
        report["error"] = str(error)
    finally:
        report["elapsed_seconds"] = round(monotonic() - started, 3)
        (directory / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    return report
