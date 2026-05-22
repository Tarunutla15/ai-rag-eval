"""
Retrieval evaluation metrics.

All functions expect:
  - retrieved_ids: ordered list of chunk ids (best first)
  - relevant_ids: set of ground-truth relevant chunk ids
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set


def _relevant_set(relevant_ids: Iterable[str]) -> Set[str]:
    return {str(x).strip() for x in relevant_ids if str(x).strip()}


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(retrieved_ids)[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(top)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top = list(retrieved_ids)[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Fraction of queries with at least one relevant chunk in top-k (success@k)."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top = set(list(retrieved_ids)[:k])
    return 1.0 if top & relevant_ids else 0.0


def mrr(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    if not relevant_ids:
        return 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
    k: int,
    *,
    graded: Optional[Dict[str, float]] = None,
) -> float:
    """
    nDCG@k with binary relevance, or graded gains from ``graded`` map.
    """
    if k <= 0:
        return 0.0

    def gain(cid: str) -> float:
        if graded and cid in graded:
            return float(graded[cid])
        return 1.0 if cid in relevant_ids else 0.0

    import math

    def dcg(ids: Sequence[str]) -> float:
        total = 0.0
        for i, cid in enumerate(ids[:k]):
            g = gain(cid)
            if g > 0:
                total += g / math.log2(i + 2)
        return total

    ideal = sorted(
        relevant_ids,
        key=lambda cid: -(graded.get(cid, 1.0) if graded else 1.0),
    )
    if graded:
        ideal = sorted(graded.keys(), key=lambda c: -graded[c])[:k]
    idcg = dcg(ideal)
    if idcg <= 0:
        return 0.0
    return dcg(list(retrieved_ids)) / idcg


def per_query_retrieval_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
    k_values: Sequence[int],
    *,
    graded: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    out: Dict[str, float] = {"mrr": mrr(retrieved_ids, relevant_ids)}
    for k in k_values:
        out[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        out[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        out[f"hit_rate@{k}"] = hit_rate_at_k(retrieved_ids, relevant_ids, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k, graded=graded)
    return out


# --- Document-level labels (any chunk from listed document_ids is relevant) ---


def precision_at_k_by_document(
    retrieved_ids: Sequence[str],
    retrieved_doc_ids: Sequence[str],
    relevant_document_ids: Set[str],
    k: int,
) -> float:
    if k <= 0 or not relevant_document_ids:
        return 0.0
    top_docs = list(retrieved_doc_ids)[:k]
    if not top_docs:
        return 0.0
    hits = sum(1 for d in top_docs if d in relevant_document_ids)
    return hits / len(top_docs)


def hit_rate_at_k_by_document(
    retrieved_doc_ids: Sequence[str],
    relevant_document_ids: Set[str],
    k: int,
) -> float:
    if k <= 0 or not relevant_document_ids:
        return 0.0
    top = set(list(retrieved_doc_ids)[:k])
    return 1.0 if top & relevant_document_ids else 0.0


def mrr_by_document(
    retrieved_doc_ids: Sequence[str],
    relevant_document_ids: Set[str],
) -> float:
    if not relevant_document_ids:
        return 0.0
    for rank, did in enumerate(retrieved_doc_ids, start=1):
        if did in relevant_document_ids:
            return 1.0 / rank
    return 0.0


def per_query_document_metrics(
    retrieved_ids: Sequence[str],
    retrieved_doc_ids: Sequence[str],
    relevant_document_ids: Set[str],
    k_values: Sequence[int],
) -> Dict[str, float]:
    out: Dict[str, float] = {
        "mrr": mrr_by_document(retrieved_doc_ids, relevant_document_ids),
    }
    for k in k_values:
        out[f"precision@{k}"] = precision_at_k_by_document(
            retrieved_ids, retrieved_doc_ids, relevant_document_ids, k
        )
        out[f"hit_rate@{k}"] = hit_rate_at_k_by_document(
            retrieved_doc_ids, relevant_document_ids, k
        )
        # recall@k omitted — requires full corpus chunk inventory per document
    return out


def aggregate_retrieval_metrics(
    per_query: List[Dict[str, float]],
) -> Dict[str, float]:
    """Mean of per-query metric dicts."""
    if not per_query:
        return {}
    keys = set()
    for row in per_query:
        keys.update(row.keys())
    return {key: sum(row.get(key, 0.0) for row in per_query) / len(per_query) for key in keys}
