"""
Production-aligned retrieval for offline evaluation (hybrid vector + keyword, optional rerank).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from eval.metrics.latency import TimedStages


def chunk_ids_from_hits(hits: List[Dict[str, Any]]) -> List[str]:
    """Ordered chunk ids from retrieval hits (best first)."""
    ids: List[str] = []
    seen = set()
    for h in hits:
        cid = (h.get("chunk_id") or "").strip()
        if not cid:
            continue
        if cid in seen:
            continue
        seen.add(cid)
        ids.append(cid)
    return ids


def is_chunk_relevant(
    hit: Dict[str, Any],
    relevant_chunk_ids: set,
    relevant_document_ids: set,
) -> bool:
    cid = (hit.get("chunk_id") or "").strip()
    did = (hit.get("document_id") or hit.get("file_id") or "").strip()
    if relevant_chunk_ids and cid in relevant_chunk_ids:
        return True
    if relevant_document_ids and did in relevant_document_ids:
        return True
    return False


def retrieve_for_eval(
    *,
    query: str,
    document_ids: List[str],
    embedding_service,
    vector_store,
    keyword_service,
    reranker_service,
    enable_keyword: bool,
    enable_reranker: bool,
    initial_top_k: int,
    rerank_top_n: int,
    vector_weight: float,
    keyword_weight: float,
    keyword_top_k: int,
    topic_terms: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], TimedStages]:
    """
    Scoped hybrid retrieval mirroring chat's document-pool path (no tech/domain filter).
    """
    from app.api.routes.chat import (
        _apply_retrieval_relevance_tuning,
        _cap_scope_document_ids,
        _merge_hybrid_results,
    )

    timing = TimedStages()
    doc_ids = _cap_scope_document_ids(document_ids)
    if not doc_ids:
        return [], timing

    t0 = time.perf_counter()
    query_embedding = embedding_service.generate_embedding(query)
    timing.set("embed", time.perf_counter() - t0)

    t0 = time.perf_counter()
    vector_results = vector_store.search(
        query_embedding=query_embedding,
        top_k=initial_top_k,
        technology=None,
        domain=None,
        document_ids=doc_ids,
        query_text=query,
    )
    timing.set("vector_search", time.perf_counter() - t0)

    keyword_results: List[Dict] = []
    if enable_keyword and keyword_service:
        t0 = time.perf_counter()
        keyword_results = keyword_service.search(
            query=query,
            top_k=keyword_top_k,
            technology=None,
            domain=None,
            document_ids=doc_ids,
        )
        timing.set("keyword_search", time.perf_counter() - t0)

    t0 = time.perf_counter()
    merged = _merge_hybrid_results(
        vector_results, keyword_results, vector_weight, keyword_weight
    )
    merged = _apply_retrieval_relevance_tuning(merged, topic_terms or [])
    timing.set("merge_tune", time.perf_counter() - t0)

    if not merged:
        return [], timing

    if enable_reranker and reranker_service and len(merged) > rerank_top_n:
        t0 = time.perf_counter()
        merged = reranker_service.rerank(query=query, chunks=merged, top_n=rerank_top_n)
        timing.set("rerank", time.perf_counter() - t0)
    elif len(merged) > rerank_top_n:
        merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        merged = merged[:rerank_top_n]

    return merged, timing
