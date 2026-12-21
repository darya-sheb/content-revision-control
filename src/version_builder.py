"""Подготовка каталога и индекса новой версии; стабильные ID при замене целых блоков."""

from dataclasses import asdict
import hashlib
import json
import math

from fragmentation import segment_document
from load_retrieval_corpus import import_corpus, load_tokenizer, split_fragment
from context_retrieval import E5Encoder, MODEL_ID, MODEL_REVISION
from patch_preview import PatchError
from verify_mapping import candidate_catalog


def rebuild_catalog(source, candidate, entries, edits, document_id, version):
    shifted = candidate_catalog(source, entries, edits)
    retained = {(x["start_offset"], x["end_offset"]): x["fragment_id"] for x in shifted}
    rebuilt = [asdict(x) for x in segment_document(candidate, document_id=document_id,
                                                  document_version=version, retained_ids=retained)]
    if [x["fragment_id"] for x in rebuilt] != [x["fragment_id"] for x in shifted]:
        raise PatchError("Структура фрагментов изменилась. Разделение/объединение пока не поддержано.")
    old_by_id = {x["fragment_id"]: x for x in entries}
    changed = {x[3] for x in edits}
    for row, expected in zip(rebuilt, shifted):
        fid = row["fragment_id"]
        if row["latex"] != expected["latex"] or row["pdf_page"] != expected["pdf_page"]:
            raise PatchError(f"Не удалось сохранить границы и страницу блока {fid}.")
        row["aliases"] = old_by_id[fid].get("aliases", [])
        # Неизменённый читаемый материал и его представление не пересчитываем.
        if fid not in changed:
            row["search_text"] = old_by_id[fid]["search_text"]
            row["search_units"] = old_by_id[fid]["search_units"]
    return rebuilt


def encode_passages(encoder, texts):
    torch = encoder.torch
    prefixed = ["passage: " + text for text in texts]
    if any(len(ids) > 512 for ids in encoder.tokenizer(prefixed, truncation=False, verbose=False)["input_ids"]):
        raise PatchError("Чанк превышает лимит E5.")
    inputs = encoder.tokenizer(prefixed, padding=True, return_tensors="pt", truncation=False)
    with torch.inference_mode():
        hidden = encoder.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        vectors = torch.nn.functional.normalize(pooled, p=2, dim=1).tolist()
    if any(len(v) != 384 or not all(math.isfinite(x) for x in v) or not any(v) for v in vectors):
        raise PatchError("Получены некорректные эмбеддинги.")
    return vectors


def index_version(connection, old_scope, new_scope, rows):
    tokenizer = load_tokenizer(None)
    chunks = [(row["fragment_id"], i, text, length) for row in rows
              for i, (text, length) in enumerate(split_fragment(row, tokenizer))]
    if not chunks or any(not 1 <= n <= 512 for _, _, _, n in chunks):
        raise PatchError("Некорректные чанки новой версии.")
    payload = json.dumps([rows, chunks], ensure_ascii=False, sort_keys=True)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    import_corpus(connection, new_scope, rows, chunks, fingerprint)
    # Переиспользуем только эмбеддинг того же чанка с неизменным текстом и ревизией модели.
    copied = connection.execute("""
        INSERT INTO retrieval_embeddings(document_id,document_version,fragment_id,chunk_index,
                                          model_id,model_revision,embedding)
        SELECT n.document_id,n.document_version,n.fragment_id,n.chunk_index,
               e.model_id,e.model_revision,e.embedding
        FROM retrieval_chunks n
        JOIN retrieval_chunks o ON o.document_id=%s AND o.document_version=%s
             AND o.fragment_id=n.fragment_id AND o.chunk_index=n.chunk_index
             AND o.chunk_text=n.chunk_text
        JOIN retrieval_embeddings e ON e.document_id=o.document_id AND e.document_version=o.document_version
             AND e.fragment_id=o.fragment_id AND e.chunk_index=o.chunk_index
             AND e.model_id=%s AND e.model_revision=%s
        WHERE n.document_id=%s AND n.document_version=%s AND vector_dims(e.embedding)=384
        ON CONFLICT DO NOTHING
    """, (*old_scope, MODEL_ID, MODEL_REVISION, *new_scope)).rowcount
    missing = connection.execute("""
        SELECT c.fragment_id,c.chunk_index,c.chunk_text
        FROM retrieval_chunks c
        WHERE c.document_id=%s AND c.document_version=%s
        AND NOT EXISTS (
            SELECT 1 FROM retrieval_embeddings e
            WHERE e.document_id=c.document_id AND e.document_version=c.document_version
            AND e.fragment_id=c.fragment_id AND e.chunk_index=c.chunk_index
            AND e.model_id=%s AND e.model_revision=%s
        )
        ORDER BY c.fragment_id,c.chunk_index
    """, (*new_scope, MODEL_ID, MODEL_REVISION)).fetchall()
    if missing:
        print(f"Пересчитываю эмбеддинги: {len(missing)} чанков.", flush=True)
        encoder = E5Encoder()
        with connection.cursor() as cursor:
            for start in range(0, len(missing), 16):
                batch = missing[start:start + 16]
                vectors = encode_passages(encoder, [x[2] for x in batch])
                cursor.executemany("""
                    INSERT INTO retrieval_embeddings(document_id,document_version,fragment_id,chunk_index,
                                                     model_id,model_revision,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s::vector)
                """, [(*new_scope, fid, i, MODEL_ID, MODEL_REVISION, json.dumps(v))
                      for (fid, i, _), v in zip(batch, vectors, strict=True)])
    actual = connection.execute("""
        SELECT count(*),min(vector_dims(embedding)),max(vector_dims(embedding))
        FROM retrieval_embeddings WHERE document_id=%s AND document_version=%s
        AND model_id=%s AND model_revision=%s
    """, (*new_scope, MODEL_ID, MODEL_REVISION)).fetchone()
    if actual != (len(chunks), 384, 384):
        raise PatchError("Новый индекс не полностью подготовлен.")
    return {"chunks": len(chunks), "embeddings_reused": copied, "embeddings_computed": len(missing)}
