"""Начальный контекст: соседние фрагменты и точный поиск E5 в pgvector."""

import json
import re
from time import monotonic

from pylatexenc.latex2text import LatexNodes2Text

from fragment_store import load_targets

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CONVERTER = LatexNodes2Text(math_mode="verbatim")
POSITION = re.compile(r"^\\PdfAt\{([-\d.]+)\}\{([-\d.]+)\}\{")
PDF_MATH = re.compile(r"\\PdfMath\{[^{}]*\}\{(.*)\}$")
PDF_LITERAL = re.compile(r"^(?:\\PdfAt\{[^{}]*\}\{[^{}]*\}\{\s*)?"
                         r"\\pdfliteral(?:\s+(?:direct|page|shipout))?\s*\{")
FONT_SIZE = re.compile(r"\\fontsize\{[^{}]*\}\{[^{}]*\}")
TOC = re.compile(r"^\\Toc(?:Lecture|Section)\{[^{}]*\}\{(.*)\}\{\d+\}%?$")


def context_latex(latex):
    """Удаляет вёрстку; обычные формулы и PdfMath сохраняет как LaTeX."""
    lines = []
    literal_depth = 0
    for raw in latex.splitlines():
        line = raw.strip()
        if literal_depth or PDF_LITERAL.match(line):
            literal_depth = max(0, literal_depth + line.count("{") - line.count("}"))
            continue
        if line.startswith("% Формула или подпись:"):
            # В реконструированном PDF часть формул есть только в таком виде.
            lines.append(line.split(":", 1)[1].strip())
            continue
        if line.startswith(("%", r"\pdfliteral", r"\put", r"\PdfPage")):
            continue
        toc = TOC.fullmatch(line)
        if toc:
            lines.append(toc[1])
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
            line = PDF_MATH.sub(lambda m: "$" + m[1] + "$", line)
        lines.append(FONT_SIZE.sub("", line))
    text = CONVERTER.latex_to_text("\n".join(lines))
    text = re.sub(r"(?<=[А-Яа-яЁё])-[ \t]*\n[ \t]*(?=[а-яё])", "", text)
    return " ".join(text.split())


class E5Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False
        )
        self.model = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False,
            use_safetensors=True, weights_only=True,
        ).eval()
        self.tokenizer.padding_side = "right"

    def encode(self, query):
        text = "query: " + query
        count = len(self.tokenizer(text, truncation=False, verbose=False)["input_ids"])
        inputs = self.tokenizer(
            text, max_length=512, truncation=True, return_tensors="pt"
        )
        with self.torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vector = self.torch.nn.functional.normalize(pooled, p=2, dim=1)[0]
        if vector.numel() != 384 or not self.torch.isfinite(vector).all() or not vector.any():
            raise ValueError("Некорректный вектор E5.")
        return vector.tolist(), count > 512


LABEL = re.compile(r"\\label\s*\{([^{}]+)\}")
REFERENCE = re.compile(r"\\(?:ref|eqref|autoref|pageref|cref|Cref)\*?\s*\{([^{}]+)\}")


def uncomment(latex):
    return re.sub(r"(?<!\\)%[^\n]*", "", latex)


def explicit_links(catalog, targets):
    """Разрешает только реальные LaTeX-ссылки с однозначной меткой."""
    labels = {}
    for item in catalog:
        for label in LABEL.findall(uncomment(item["latex"])):
            labels.setdefault(label.strip(), []).append(item["fragment_id"])
    target_ids = {item["fragment_id"] for item in targets}
    linked = {}
    for target in targets:
        for value in REFERENCE.findall(uncomment(target["latex"])):
            for label in value.split(","):
                label = label.strip()
                matches = labels.get(label, [])
                if len(matches) == 1 and matches[0] not in target_ids:
                    fid = matches[0]
                    if fid not in linked and len(linked) == 2:
                        continue
                    if label not in linked.setdefault(fid, []):
                        linked[fid].append(label)
    return linked


def remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Истёк бюджет времени поиска.")
    return seconds


def execute(connection, deadline, sql, params):
    # Ограничиваем время SQL остатком бюджета этапа.
    connection.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (str(max(1, int(remaining(deadline) * 1000))),),
    )
    answer = connection.execute(sql, params)
    remaining(deadline)
    return answer


def check_index(connection, scope, deadline):
    expected = execute(connection, deadline,
        "SELECT count(*) FROM retrieval_chunks WHERE document_id = %s AND document_version = %s",
        scope,
    ).fetchone()[0]
    actual = execute(connection, deadline, """
        SELECT count(*), min(vector_dims(embedding)), max(vector_dims(embedding))
        FROM retrieval_embeddings
        WHERE document_id = %s AND document_version = %s
          AND model_id = %s AND model_revision = %s
        """, (*scope, MODEL_ID, MODEL_REVISION)
    ).fetchone()
    if not expected or actual != (expected, 384, 384):
        raise ValueError("Индекс E5 отсутствует или не соответствует чанкам версии.")


def search(connection, scope, query, excluded, encoder, limit, deadline):
    remaining(deadline)
    vector, truncated = encoder.encode(query)
    results = execute(connection, deadline, """
        SELECT fragment_id, min(embedding <=> %s::vector) AS distance
        FROM retrieval_embeddings
        WHERE document_id = %s AND document_version = %s
          AND model_id = %s AND model_revision = %s
          AND NOT (fragment_id = ANY(%s::text[]))
        GROUP BY fragment_id
        ORDER BY distance, fragment_id
        LIMIT %s
        """,
        (json.dumps(vector), *scope, MODEL_ID, MODEL_REVISION, list(excluded), limit),
    ).fetchall()
    return [row[0] for row in results], truncated


def load_context(connection, scope, source_path, catalog, ranked, deadline):
    if not ranked:
        return []
    remaining(deadline)
    connection.execute("SELECT set_config('statement_timeout', %s, true)",
                       (str(max(1, int(remaining(deadline) * 1000))),))
    checked = load_targets(connection, source_path, *scope, [x[0] for x in ranked], catalog)
    by_id = {item["fragment_id"]: item for item in checked}
    result = []
    for fid, kind, labels in ranked:
        remaining(deadline)
        text = context_latex(by_id[fid]["latex"])
        if text:
            item = {"fragment_id": fid, "document_version": scope[1],
                    "kind": kind, "context_latex": text}
            if labels:
                item["labels"] = labels
            result.append(item)
    return result


from telemetry import traced, generation, report_record, flush

@traced("context-retrieval")
def collect_context(connection, scope, source_path, catalog, targets, comment, encoder, deadline):
    ids = [target["fragment_id"] for target in targets]
    links = explicit_links(catalog, targets)
    neighbors = execute(connection, deadline, """
        SELECT fragment_id FROM retrieval_fragments
        WHERE document_id = %s AND document_version = %s
          AND order_index = ANY(%s::integer[])
        ORDER BY order_index
        """, (*scope, [targets[0]["order"] - 1, targets[-1]["order"] + 1]),
    ).fetchall()
    neighbor_ids = [row[0] for row in neighbors if row[0] not in ids and row[0] not in links]
    entries = {item["fragment_id"]: item for item in catalog}
    query = "\n".join([comment, *(entries[fid]["search_text"] for fid in ids)])
    check_index(connection, scope, deadline)
    retrieved, truncated = search(
        connection, scope, query, ids + list(links) + neighbor_ids, encoder, 2, deadline
    )
    # Порядок важен: при переполнении удаляем с конца.
    ranked = [(fid, "reference", labels) for fid, labels in links.items()]
    ranked += [(fid, "neighbor", []) for fid in neighbor_ids]
    ranked += [(fid, "retrieved", []) for fid in retrieved]
    return load_context(connection, scope, source_path, catalog, ranked, deadline), truncated


@traced("context-followup")
def search_more(connection, scope, source_path, catalog, queries, excluded, encoder, deadline):
    """Один раунд: лучший новый ID на запрос, всего не более двух."""
    check_index(connection, scope, deadline)
    excluded = set(excluded)
    ranked = []
    truncated = False
    for query in queries:
        ids, was_truncated = search(
            connection, scope, query, sorted(excluded), encoder, 1, deadline
        )
        truncated |= was_truncated
        for fid in ids:
            excluded.add(fid)
            ranked.append((fid, "followup", []))
    return load_context(connection, scope, source_path, catalog, ranked, deadline), truncated
