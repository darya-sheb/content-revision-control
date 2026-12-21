"""Сравнение локальных энкодеров на точном поиске через pgvector."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import psycopg


K = 2
SCHEMA = """
CREATE TABLE IF NOT EXISTS retrieval_embeddings (
    document_id text NOT NULL,
    document_version integer NOT NULL,
    fragment_id text NOT NULL,
    chunk_index integer NOT NULL,
    model_id text NOT NULL,
    model_revision text NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (document_id, document_version, model_id, model_revision, fragment_id, chunk_index),
    FOREIGN KEY (document_id, document_version, fragment_id, chunk_index)
        REFERENCES retrieval_chunks (document_id, document_version, fragment_id, chunk_index)
)
"""
SEARCH_SQL = """
SELECT fragment_id, min(embedding <=> %(query)s::vector) AS distance
FROM retrieval_embeddings
WHERE document_id = %(document_id)s AND document_version = %(version)s
  AND model_id = %(model_id)s AND model_revision = %(revision)s
  AND NOT (fragment_id = ANY(%(excluded)s::text[]))
GROUP BY fragment_id
ORDER BY distance, fragment_id
LIMIT %(limit)s
"""


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    dimension: int
    limit: int
    pooling: str
    query_prefix: str
    passage_prefix: str
    safetensors: bool = True


MODELS = {
    "e5": Model(
        "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        384, 512, "mean", "query: ", "passage: ",
    ),
    "bge": Model(
        "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181",
        1024, 8192, "cls", "", "", safetensors=False,
    ),
    "rosberta": Model(
        "ai-forever/ru-en-RoSBERTa", "89fb1651989adbb1cfcfdedafd7d102951ad0555",
        1024, 512, "cls", "search_query: ", "search_document: ",
    ),
}


class Encoder:
    def __init__(self, spec, torch):
        from transformers import AutoModel, AutoTokenizer

        self.spec = spec
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.repo, revision=spec.revision, trust_remote_code=False,
        )
        self.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            spec.repo, revision=spec.revision, trust_remote_code=False,
            use_safetensors=spec.safetensors, weights_only=True,
        ).eval()

    def encode(self, texts, *, query):
        spec = self.spec
        prefix = spec.query_prefix if query else spec.passage_prefix
        texts = [prefix + text for text in texts]
        enc = self.tokenizer(
            texts, verbose=False, return_length=True, truncation=False, padding=False,
        )
        truncated = sum(length > spec.limit for length in enc["length"])
        if truncated and not query:
            raise ValueError(
                f"{spec.repo}: {truncated} чанков в батче превышают лимит {spec.limit}. "
                "Для сравнения на одинаковых входах сначала пересоберите общий набор чанков."
            )
        inputs = self.tokenizer(
            texts, max_length=spec.limit, truncation=True, padding=True, return_tensors="pt",
        )
        with self.torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            if spec.pooling == "mean":
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            else:
                pooled = hidden[:, 0]
            vectors = self.torch.nn.functional.normalize(pooled, p=2, dim=1).tolist()
        if any(
            len(vector) != spec.dimension or not all(map(math.isfinite, vector)) or not any(vector)
            for vector in vectors
        ):
            raise ValueError(f"{spec.repo}: получен некорректный эмбеддинг.")
        return vectors, truncated


def read_cases(inputs_path, gold_path, scope, fragments):
    with inputs_path.open(encoding="utf-8") as stream:
        inputs = {}
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["id"] in inputs:
                    raise ValueError(f"Повторный ID запроса: {row['id']}.")
                inputs[row["id"]] = row["input"]

    order_to_id = {value[0]: fid for fid, value in fragments.items()}
    cases = []
    for gold in json.loads(gold_path.read_text(encoding="utf-8")):
        ref = gold["case_ref"]
        case = inputs[ref]
        if (case["document_id"], case["document_version"]) != scope:
            raise ValueError(f"{ref}: вход относится к другому документу или версии.")
        target_ids = case["target_fragment_ids"]
        if not target_ids or len(set(target_ids)) != len(target_ids):
            raise ValueError(f"{ref}: цели должны быть непустыми и без дублей.")
        target_ids = sorted(target_ids, key=lambda fid: fragments[fid][0])
        neighbors = [
            order_to_id[order]
            for order in (fragments[target_ids[0]][0] - 1, fragments[target_ids[-1]][0] + 1)
            if order in order_to_id
        ]
        requirements = [
            [set(alternative) for alternative in req["alternatives"]]
            for req in gold["requirements"]
        ]
        if not requirements or any(
            not options or any(not option or option - fragments.keys() or option.intersection(target_ids)
                               for option in options)
            for options in requirements
        ):
            raise ValueError(f"{ref}: эталон содержит отсутствующие ID, цель или пустое условие.")
        query = "\n".join([case["change_request"], *(fragments[fid][1] for fid in target_ids)])
        cases.append((ref, query, target_ids, neighbors, requirements))
    if not cases:
        raise ValueError("Нет запросов для оценки.")
    return cases


def index_model(conn, scope, chunks, name, spec, encoder, batch_size):
    existing = conn.execute(
        """
        SELECT count(*), min(vector_dims(embedding)), max(vector_dims(embedding))
        FROM retrieval_embeddings
        WHERE document_id = %s AND document_version = %s AND model_id = %s AND model_revision = %s
        """,
        (*scope, spec.repo, spec.revision),
    ).fetchone()
    if existing == (len(chunks), spec.dimension, spec.dimension):
        print(f"{name}: эмбеддинги уже в базе.", flush=True)
        return None
    if existing[0]:
        raise ValueError(f"{name}: в базе обнаружен неполный или несовместимый набор эмбеддингов.")
    started = perf_counter()
    sql = """
        INSERT INTO retrieval_embeddings (
            document_id, document_version, fragment_id, chunk_index,
            model_id, model_revision, embedding
        ) VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT DO NOTHING
    """
    with conn.transaction(), conn.cursor() as cursor:
        for left in range(0, len(chunks), batch_size):
            batch = chunks[left:left + batch_size]
            vectors, _ = encoder.encode([row[2] for row in batch], query=False)
            cursor.executemany(sql, [
                (*scope, fragment_id, index, spec.repo, spec.revision, json.dumps(vector))
                for (fragment_id, index, _), vector in zip(batch, vectors, strict=True)
            ])
            done = left + len(batch)
            if done == len(chunks) or done % (batch_size * 20) == 0:
                print(f"{name}: {done}/{len(chunks)} чанков", flush=True)
    return round(perf_counter() - started, 3)


def rank(conn, scope, spec, vector, excluded):
    params = {
        "document_id": scope[0], "version": scope[1], "model_id": spec.repo,
        "revision": spec.revision, "query": json.dumps(vector), "excluded": excluded,
        "limit": K,
    }
    return [row[0] for row in conn.execute(SEARCH_SQL, params)]


def hits(requirements, ids):
    found = set(ids)
    return sum(any(option <= found for option in options) for options in requirements)


def evaluate(conn, scope, spec, encoder, cases):
    # Прогрев вне измерения времени.
    vector = encoder.encode([cases[0][1]], query=True)[0][0]
    rank(conn, scope, spec, vector, cases[0][2])
    rows = []
    for case_id, query, targets, neighbors, requirements in cases:
        start = perf_counter()
        vectors, truncated = encoder.encode([query], query=True)
        vector = vectors[0]
        encoded = perf_counter()
        retrieved = rank(conn, scope, spec, vector, targets)
        found = hits(requirements, retrieved)
        finished = perf_counter()
        next_results = rank(conn, scope, spec, vector, targets + neighbors)
        baseline = hits(requirements, neighbors)
        with_neighbors = hits(requirements, neighbors + next_results)
        rows.append({
            "id": case_id,
            "requirements": len(requirements),
            "neighbors": neighbors,
            "top2": retrieved,
            "hits": found,
            "top2_without_neighbors": next_results,
            "neighbor_hits": baseline,
            "context_hits": with_neighbors,
            "encoding_ms": round(1000 * (encoded - start), 3),
            "sql_ms": round(1000 * (finished - encoded), 3),
            "total_ms": round(1000 * (finished - start), 3),
            "query_truncated": bool(truncated),
        })
    latencies = sorted(r["total_ms"] for r in rows)
    residual = [r for r in rows if r["requirements"] > r["neighbor_hits"]]
    return {
        "cases": len(rows),
        "recall_at_2": mean(r["hits"] / r["requirements"] for r in rows),
        "all_components_at_2": sum(r["hits"] == r["requirements"] for r in rows),
        "neighbor_recall": mean(r["neighbor_hits"] / r["requirements"] for r in rows),
        "context_recall": mean(r["context_hits"] / r["requirements"] for r in rows),
        "search_recall_after_neighbors": mean(
            (r["context_hits"] - r["neighbor_hits"]) / (r["requirements"] - r["neighbor_hits"])
            for r in residual
        ) if residual else None,
        "cases_needing_search_after_neighbors": len(residual),
        "p95_ms": latencies[math.ceil(0.95 * len(rows)) - 1],
        "queries_truncated": sum(r["query_truncated"] for r in rows),
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--inputs", type=Path, default=Path("eval/inputs/retrieval-inputs-v1.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("eval/golden/retrieval-gold-v1.json"))
    parser.add_argument("--out", type=Path, default=Path("results/retrieval-pgvector.json"))
    parser.add_argument("--document-id", default="matcompbook_corpus")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.version) < 1:
        parser.error("Размер батча, число потоков и версия должны быть положительными.")
    url = os.environ.get("DATABASE_URL")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    if not url and not password:
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")

    import torch

    torch.set_num_threads(args.threads)
    scope = (args.document_id, args.version)
    connection = {"conninfo": url} if url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision", "user": "crc",
        "password": password,
    }
    report = {
        "document_id": scope[0], "document_version": scope[1],
        "top_k": K, "cpu_threads": args.threads, "batch_size": args.batch_size,
        "torch_version": torch.__version__, "models": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(autocommit=True, connect_timeout=10, **connection) as conn:
        conn.execute(SCHEMA)
        fragments = {
            fid: (order, text)
            for fid, order, text in conn.execute(
                """
                SELECT fragment_id, order_index, search_text FROM retrieval_fragments
                WHERE document_id = %s AND document_version = %s
                """, scope,
            )
        }
        chunks = list(conn.execute(
            """
            SELECT fragment_id, chunk_index, chunk_text FROM retrieval_chunks
            WHERE document_id = %s AND document_version = %s
            ORDER BY fragment_id, chunk_index
            """, scope,
        ))
        if not chunks:
            parser.error("В PostgreSQL нет чанков для указанного документа и версии.")
        report["chunks"] = len(chunks)
        cases = read_cases(args.inputs, args.gold, scope, fragments)

        for name in dict.fromkeys(args.models):
            spec = MODELS[name]
            print(f"{name}: загружаю {spec.repo} на CPU", flush=True)
            encoder = Encoder(spec, torch)
            seconds = index_model(conn, scope, chunks, name, spec, encoder, args.batch_size)
            summary, rows = evaluate(conn, scope, spec, encoder, cases)
            del encoder
            report["models"][name] = {
                "repo": spec.repo, "revision": spec.revision, "dimension": spec.dimension,
                "index_seconds": seconds, "summary": summary, "cases": rows,
            }
            print(
                f"{name}: Recall@2 {summary['recall_at_2']:.1%}, "
                f"полный контекст {summary['context_recall']:.1%}, "
                f"p95 {summary['p95_ms']:.0f} мс", flush=True,
            )
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
