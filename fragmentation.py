"""Сегментация LaTeX. Диапазоны задаются в символах Python от начала исходника."""

import argparse
from bisect import bisect_right
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from pylatexenc.latex2text import LatexNodes2Text
from pylatexenc.latexwalker import (
    LatexCharsNode,
    LatexEnvironmentNode,
    LatexMacroNode,
    LatexWalker,
)

PAGE = re.compile(r"(?m)^% Страница (\d+) полного PDF\.[^\S\n]*$")
POSITION = re.compile(r"^\\PdfAt\{([-\d.]+)\}\{([-\d.]+)\}\{")
PDF_LITERAL = re.compile(r"^(?:\\PdfAt\{[^{}]*\}\{[^{}]*\}\{\s*)?"
                         r"\\pdfliteral(?:\s+(?:direct|page|shipout))?\s*\{")
TOC_ENTRY = re.compile(r"^\\Toc(?:Lecture|Section)\{[^{}]*\}\{(.*)\}\{\d+\}%?$")
FONT_SIZE = re.compile(r"\\fontsize\{[^{}]*\}\{[^{}]*\}")
PDF_MATH = re.compile(r"\\PdfMath\{[^{}]*\}\{(.*)\}$")
MATH = re.compile(
    r"(?P<display>\$\$.*?\$\$)|(?P<inline>\$(?:\\.|[^$])*?\$)|"
    r"(?P<bracket>\\\[.*?\\\]|\\\(.*?\\\))|"
    r"(?P<environment>\\begin\{(?P<env>equation\*?|align\*?|gather\*?|multline\*?)\}"
    r".*?\\end\{(?P=env)\})",
    re.DOTALL,
)
MARKER = re.compile(r"(CRCFORMULASLOT\d+X)")
STRUCTURAL_TEXT = re.compile(
    r"^(Определение|Теорема|Утверждение|Лемма|Следствие|Доказательство|Замечание|Пример)"
    r"(?=[. :]|$)",
    re.IGNORECASE,
)
STRUCTURAL_KINDS = {
    "определение": "definition", "теорема": "theorem", "утверждение": "proposition",
    "лемма": "lemma", "следствие": "corollary", "доказательство": "proof",
    "замечание": "remark", "пример": "example",
}
HEADINGS = {"chapter", "section", "subsection", "subsubsection", "paragraph"}
PDF_PAGE = re.compile(r"(?m)^\\PdfPage\{[^\S\r\n]*%?[^\S\r\n]*\r?$")
CLOSING_BRACE = re.compile(r"(?m)^\}[^\S\r\n]*%?[^\S\r\n]*\r?$")
PDF_SECTION = re.compile(r"(?:Лекция\s+)?(\d+(?:\.\d+)*)(?:\.\s*|\s+|$)")
LAYOUT_PREFIX = re.compile(r"^(?:\\(?:bfseries|itshape|selectfont)\s*|\s+)+")
PARAGRAPH_GAP = re.compile(r"(?:\r?\n)[ \t]*(?:\r?\n)+")
CONVERTER = LatexNodes2Text(math_mode="text")


@dataclass(frozen=True)
class Fragment:
    fragment_id: str
    aliases: tuple[str, ...]
    document_id: str
    document_version: int
    start_offset: int
    end_offset: int
    tex_line_start: int
    tex_line_end: int
    order: int
    section_id: str | None
    pdf_page: int | None
    fragment_kind: str
    latex: str
    search_text: str
    search_units: tuple[tuple[str, str], ...]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_search_units(latex):
    """Возвращает читаемый текст и формулы отдельными атомами."""
    lines = []
    formulas = {}

    def slot(formula):
        name = f"CRCFORMULASLOT{len(formulas)}X"
        formulas[name] = " ".join(unicodedata.normalize("NFKC", formula).split())
        return f" {name} "
    literal_depth = 0
    for raw in latex.splitlines():
        line = raw.strip()
        if literal_depth or PDF_LITERAL.match(line):
            literal_depth = max(0, literal_depth + line.count("{") - line.count("}"))
            continue
        if line.startswith("% Формула или подпись:"):
            lines.append(slot(line.split(":", 1)[1]))
            continue
        if line.startswith(("%", r"\pdfliteral", r"\put", r"\PdfPage")):
            continue
        toc_entry = TOC_ENTRY.fullmatch(line)
        if toc_entry:
            lines.append(toc_entry[1] + ".")
            continue
        pos = POSITION.match(line)
        if pos:
            line = re.sub(r"\}%?\s*$", "", line[pos.end():])
            if r"\csname" in line or re.search(r"\\char(?=\d|\s)", line):
                continue
            if float(pos[2]) >= 740 and re.fullmatch(
                r"(?:\\makebox\[0pt\]\[c\]\{)?\d+\}?",
                re.sub(r"\\(?:selectfont|bfseries|itshape)\s*", "", FONT_SIZE.sub("", line)).strip(),
            ):
                continue
            line = PDF_MATH.sub(lambda match: slot(CONVERTER.latex_to_text(match[1])), line)
        lines.append(FONT_SIZE.sub("", line))
    marked = MATH.sub(lambda match: slot(CONVERTER.latex_to_text(match[0])), "\n".join(lines))
    text = CONVERTER.latex_to_text(marked)
    text = re.sub(r"(?<=[А-Яа-яЁё])-[ \t]*\n[ \t]*(?=[а-яё])", "", text)
    out = []
    for token in MARKER.split(text):
        if token in formulas:
            if formulas[token]:
                out.append(("math", formulas[token]))
        else:
            cleaned = " ".join(unicodedata.normalize("NFKC", token).split())
            if cleaned:
                out.append(("text", cleaned))
    return tuple(out)


def to_search_text(latex):
    return " ".join(text for _, text in to_search_units(latex))


def _native_spans(source, start, end):
    """Делит обычный LaTeX на абзацы и узлы верхнего уровня."""
    nodes, _, _ = LatexWalker(source[start:end], tolerant_parsing=True).get_latex_nodes()
    document = next((n for n in nodes if isinstance(n, LatexEnvironmentNode)
                     and n.environmentname == "document"), None)
    if document is not None:
        nodes = document.nodelist
        if not nodes:
            return
    if not nodes:
        return
    left = start + nodes[0].pos
    right = start + nodes[-1].pos + nodes[-1].len
    cuts = {left: "paragraph", right: "paragraph"}
    for node in nodes:
        node_start = start + node.pos
        node_end = node_start + node.len
        if isinstance(node, LatexEnvironmentNode) and node.environmentname in {
            "definition", "theorem", "lemma", "proposition", "corollary",
            "remark", "example", "proof",
        }:
            cuts[node_start] = node.environmentname
            cuts.setdefault(node_end, "paragraph")
            if node.environmentname == "proof":
                for child in node.nodelist:
                    if isinstance(child, LatexCharsNode):
                        for gap in PARAGRAPH_GAP.finditer(child.chars):
                            boundary = start + child.pos + gap.end()
                            remaining = source[boundary:node_end]
                            if not re.fullmatch(r"\s*(?:%[^\n]*\n\s*)*\\end\{proof\}", remaining):
                                cuts.setdefault(boundary, "proof")
        elif isinstance(node, LatexMacroNode) and node.macroname in HEADINGS:
            cuts[node_start] = "heading"
            cuts.setdefault(node_end, "paragraph")
        elif isinstance(node, LatexMacroNode) and node.macroname == "par":
            cuts.setdefault(node_end, "paragraph")
        elif isinstance(node, LatexCharsNode):
            for gap in PARAGRAPH_GAP.finditer(node.chars):
                cuts.setdefault(node_start + gap.end(), "paragraph")
    points = sorted(cuts)
    for i, j in zip(points, points[1:]):
        yield i, j, cuts[i], None


def _positioned_spans(source, start, end):
    """Границы строк реконструированного слоя PdfAt в этом конспекте."""
    offset = left = start
    last_y = None
    kind = "paragraph"
    section = None
    for line in source[start:end].splitlines(keepends=True):
        stripped = line.strip()
        pos = POSITION.match(stripped)
        if pos and FONT_SIZE.search(stripped):
            x, y = float(pos[1]), float(pos[2])
            content = stripped[pos.end():].removesuffix("%").removesuffix("}")
            content = FONT_SIZE.sub("", content)
            title = LAYOUT_PREFIX.sub("", content)
            structural = STRUCTURAL_TEXT.match(title) if x <= 105 else None
            number = PDF_SECTION.match(title) if (
                x <= 62 and re.search(r"\\fontsize\{(?:12|14(?:\.4)?|17(?:\.28)?)\}", stripped)
                and r"\bfseries" in content
            ) else None
            if y >= 740 and re.fullmatch(
                r"(?:\\makebox\[0pt\]\[c\]\{)?\d+\}?", title
            ):
                break
            if last_y is None or abs(y - last_y) > 2:
                if last_y is not None and (
                    kind == "heading" or (x <= 105 and (structural or number or y - last_y >= 17))
                ):
                    yield left, offset, kind, section
                    left = offset
                    kind = "proof" if kind == "proof" else "paragraph"
                    section = None
                if number:
                    kind, section = "heading", number[1]
                elif structural:
                    kind = STRUCTURAL_KINDS[structural[1].casefold()]
                last_y = y
        offset += len(line)
    if offset > left:
        yield left, offset, kind, section


def segment_document(source, *, document_id, document_version, retained_ids=None):
    """Сегментирует исходник без eval-данных.

    retained_ids — необязательный словарь {(start_offset, end_offset): fragment_id}
    для диапазонов новой версии, чью идентичность уже установил издатель.
    Он сохраняет ID, не задавая границы нарезки. PDF-привязку проверяет импорт.
    """
    if document_version < 1 or not document_id.strip():
        raise ValueError("Укажите ID документа и положительную версию.")
    retained_ids = dict(retained_ids or {})
    if any(not fid for fid in retained_ids.values()) or (
        len(retained_ids) != len(set(retained_ids.values()))
    ):
        raise ValueError("Сохранённые ID должны быть непустыми и уникальными.")
    positions = [0, *(m.end() for m in re.finditer("\n", source))]
    markers = list(PAGE.finditer(source))

    spans = []
    if markers:
        for i, marker in enumerate(markers):
            left = marker.end()
            right = markers[i + 1].start() if i + 1 < len(markers) else len(source)
            wrapper = PDF_PAGE.search(source, left, right)
            if wrapper:
                closing = list(CLOSING_BRACE.finditer(source, wrapper.end(), right))
                if not closing:
                    raise ValueError(f"Незакрытый PdfPage на странице {marker[1]}.")
                page_spans = _positioned_spans(source, wrapper.end(), closing[-1].start())
            else:
                page_spans = _native_spans(source, left, right)
            spans.extend((*span, int(marker[1])) for span in page_spans)
    else:
        spans.extend((*span, None) for span in _native_spans(source, 0, len(source)))

    used = set(retained_ids.values())
    retained = set()
    out = []
    section_id = None
    for start, end, kind, section, page in spans:
        # Границы — полуоткрытые, в символах Python. Переносы исходника сохраняются.
        while start < end and source[start].isspace():
            start += 1
        latex = source[start:end]
        units = to_search_units(latex)
        if not units:
            continue
        text = " ".join(value for _, value in units)
        if kind == "heading":
            section_id = section or text
        fid = retained_ids.get((start, end))
        if fid:
            retained.add((start, end))
        else:
            prefix = _auto_id(document_id, latex)
            fid = prefix
            suffix = 2
            while fid in used:
                fid = f"{prefix}-{suffix}"
                suffix += 1
            used.add(fid)
        out.append(Fragment(
            fragment_id=fid, aliases=(), document_id=document_id,
            document_version=document_version, start_offset=start, end_offset=end,
            tex_line_start=bisect_right(positions, start),
            tex_line_end=bisect_right(positions, end - 1),
            order=len(out), section_id=section_id, pdf_page=page,
            fragment_kind=kind, latex=latex, search_text=text, search_units=units,
        ))
    if retained_ids.keys() - retained:
        raise ValueError("Сохранённый ID указывает на диапазон вне результатов нарезки.")
    return out


def _auto_id(document_id, latex):
    digest = sha256((document_id + "\0" + latex).encode()).hexdigest()[:16]
    return "search-" + digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--document-id", default="matcompbook_corpus")
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    with args.source.open(encoding="utf-8", newline="") as f:
        source = f.read()
    fragments = segment_document(
        source, document_id=args.document_id, document_version=args.version,
    )
    if not fragments:
        parser.error("Из исходника не извлечено ни одного фрагмента.")
    if args.output.resolve() == args.source.resolve():
        parser.error("Для JSONL укажите путь, отличный от пути исходника.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, (asdict(f) for f in fragments))
    print(f"Сохранено {len(fragments)} фрагментов в {args.output}")


if __name__ == "__main__":
    main()
