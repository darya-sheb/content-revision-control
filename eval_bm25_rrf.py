"""Сравнивает BM25, E5-small и RRF на общем каталоге из PostgreSQL."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import psycopg
from rank_bm25 import BM25Okapi

from eval_pgvector import Encoder, K, MODELS, SEARCH_SQL, hits, read_cases


POOL_DEPTH = 20
RRF_K = 60
WORDS = re.compile(r"[^\W_]+")


def words(text):
    return WORDS.findall(text.casefold())


def bm25_rank(index, chunks, tokens, excluded):
    tokens = list(dict.fromkeys(tokens))
    if not tokens:
        return []
    terms = set(tokens)
    excluded = set(excluded)
    best_score = {}
    for (fid, _, _), counts, score in zip(
        chunks, index.doc_freqs, index.get_scores(tokens), strict=True,
    ):
        if fid not in excluded and not terms.isdisjoint(counts):
            best_score[fid] = max(best_score.get(fid, -math.inf), float(score))
    return sorted(best_score, key=lambda fid: (-best_score[fid], fid))[:POOL_DEPTH]


def fuse(lexical, dense, e5_weight=1):
    scores = defaultdict(float)
    for ranking, weight in ((lexical, 1), (dense, e5_weight)):
        for position, fid in enumerate(ranking, start=1):
            scores[fid] += weight / (RRF_K + position)
    return sorted(scores, key=lambda fid: (-scores[fid], fid))[:K]


def dense_rank(conn, scope, spec, vector, excluded):
    params = {
        "document_id": scope[0], "version": scope[1], "model_id": spec.repo,
        "revision": spec.revision, "query": json.dumps(vector),
        "excluded": excluded, "limit": POOL_DEPTH,
    }
    return [fid for fid, _ in conn.execute(SEARCH_SQL, params)]


def search(conn, scope, spec, vector, index, chunks, query, excluded, e5_weight):
    start = perf_counter()
    lexical = bm25_rank(index, chunks, words(query), excluded)
    after_lexical = perf_counter()
    dense = dense_rank(conn, scope, spec, vector, excluded)
    after_dense = perf_counter()
    hybrid = fuse(lexical, dense, e5_weight)
    return (
        {"e5": dense[:K], "bm25": lexical[:K], "rrf": hybrid},
        after_lexical - start,
        after_dense - after_lexical,
        perf_counter() - after_dense,
    )


def summarize(rows):
    latencies = sorted(row["total_ms"] for row in rows)
    residual = [row for row in rows if row["requirements"] > row["neighbor_hits"]]
    return {
        "cases": len(rows),
        "recall_at_2": mean(row["hits"] / row["requirements"] for row in rows),
        "all_components_at_2": sum(row["hits"] == row["requirements"] for row in rows),
        "neighbor_recall": mean(row["neighbor_hits"] / row["requirements"] for row in rows),
        "context_recall": mean(row["context_hits"] / row["requirements"] for row in rows),
        "all_components_in_context": sum(row["context_hits"] == row["requirements"] for row in rows),
        "search_recall_after_neighbors": mean(
            (row["context_hits"] - row["neighbor_hits"]) /
            (row["requirements"] - row["neighbor_hits"])
            for row in residual
        ) if residual else None,
        "cases_needing_search_after_neighbors": len(residual),
        "p95_ms": latencies[math.ceil(0.95 * len(rows)) - 1],
        "queries_truncated": sum(row["query_truncated"] for row in rows),
    }


def evaluate(conn, scope, spec, encoder, chunks, cases, e5_weight=1):
    index = BM25Okapi([words(text) for _, _, text in chunks])
    _, query, targets, _, _ = cases[0]
    vectors, _ = encoder.encode([query], query=True)
    search(conn, scope, spec, vectors[0], index, chunks, query, targets, e5_weight)

    output = {method: [] for method in ("e5", "bm25", "rrf")}
    for case_id, query, targets, neighbors, requirements in cases:
        start = perf_counter()
        vectors, truncated = encoder.encode([query], query=True)
        encoding = perf_counter() - start
        top, lexical, sql, fusion = search(
            conn, scope, spec, vectors[0], index, chunks, query, targets, e5_weight,
        )
        other, _, _, _ = search(
            conn, scope, spec, vectors[0], index, chunks, query, targets + neighbors, e5_weight,
        )
        timing = {"e5": encoding + sql, "bm25": lexical, "rrf": encoding + sql + lexical + fusion}
        baseline = hits(requirements, neighbors)
        for method, rows in output.items():
            rows.append({
                "id": case_id,
                "requirements": len(requirements),
                "neighbors": neighbors,
                "top2": top[method],
                "hits": hits(requirements, top[method]),
                "top2_without_neighbors": other[method],
                "neighbor_hits": baseline,
                "context_hits": hits(requirements, neighbors + other[method]),
                "total_ms": round(1000 * timing[method], 3),
                "query_truncated": bool(truncated) if method != "bm25" else False,
            })
    return {method: {"summary": summarize(rows), "cases": rows} for method, rows in output.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("eval/inputs/retrieval-inputs-v1.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("eval/golden/retrieval-gold-v1.json"))
    parser.add_argument("--out", type=Path, default=Path("results/retrieval-bm25-rrf.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--e5-weight", type=int, default=1, help="Вес E5 в RRF. Вес BM25 равен 1.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Число CPU-потоков должно быть положительным.")
    if args.e5_weight < 1:
        parser.error("Вес E5 должен быть положительным.")
    url = os.environ.get("DATABASE_URL")
    password = os.environ.get("CRC_POSTGRES_PASSWORD")
    if not url and not password:
        parser.error("Задайте CRC_POSTGRES_PASSWORD или DATABASE_URL.")
    options = {"conninfo": url} if url else {
        "host": "127.0.0.1", "port": 5433, "dbname": "content_revision", "user": "crc",
        "password": password,
    }

    import torch

    torch.set_num_threads(args.threads)
    spec = MODELS["e5"]
    scope = ("matcompbook_corpus", 1)
    with psycopg.connect(autocommit=True, connect_timeout=10, **options) as conn:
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
        count = conn.execute(
            """
            SELECT count(*) FROM retrieval_embeddings
            WHERE document_id = %s AND document_version = %s
              AND model_id = %s AND model_revision = %s
            """, (*scope, spec.repo, spec.revision),
        ).fetchone()[0]
        if not chunks or count != len(chunks):
            parser.error("Каталог или полный набор эмбеддингов E5-small отсутствует.")
        cases = read_cases(args.inputs, args.gold, scope, fragments)
        print(f"{len(cases)} кейсов, {len(chunks)} чанков. Загружаю E5-small для кодирования запросов.")
        print(f"RRF: E5:BM25 = {args.e5_weight}:1.")
        models = evaluate(conn, scope, spec, Encoder(spec, torch), chunks, cases, args.e5_weight)

    report = {
        "document_id": scope[0], "document_version": scope[1], "chunks": len(chunks),
        "top_k": K, "rrf_pool_depth": POOL_DEPTH, "rrf_k": RRF_K,
        "rrf_weights": {"e5": args.e5_weight, "bm25": 1},
        "cpu_threads": args.threads, "torch_version": torch.__version__,
        "dense_model": spec.repo, "dense_revision": spec.revision, "models": models,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for method, result in models.items():
        s = result["summary"]
        print(
            f"{method}: Recall@2 {s['recall_at_2']:.1%}, "
            f"контекст с соседями {s['context_recall']:.1%}, "
            f"все компоненты в {s['all_components_in_context']}/{s['cases']} кейсах, "
            f"p95 {s['p95_ms']:.0f} мс"
        )
    print(args.out)


if __name__ == "__main__":
    main()
