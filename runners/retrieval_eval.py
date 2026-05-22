"""Run retrieval metrics over a labeled dataset."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from eval.config import EvalConfig
from eval.dataset.loader import EvalCase, EvalDataset
from eval.metrics.retrieval import (
    aggregate_retrieval_metrics,
    per_query_document_metrics,
    per_query_retrieval_metrics,
)
from eval.pipeline.retrieve import chunk_ids_from_hits, retrieve_for_eval
from app.config import settings

from eval.runners._services import get_eval_services


def _doc_ids_from_hits(hits: List[Dict]) -> List[str]:
    out: List[str] = []
    for h in hits:
        did = (h.get("document_id") or h.get("file_id") or "").strip()
        out.append(did)
    return out


def _score_case(
    case: EvalCase,
    hits: List[Dict],
    k_values: List[int],
) -> Dict[str, float]:
    retrieved_ids = chunk_ids_from_hits(hits)
    retrieved_doc_ids = _doc_ids_from_hits(hits)

    if case.uses_document_level_labels():
        return per_query_document_metrics(
            retrieved_ids,
            retrieved_doc_ids,
            case.resolved_relevant_document_ids(),
            k_values,
        )

    relevant = case.resolved_relevant_chunk_ids()
    grades = case.chunk_relevance_grades or None
    return per_query_retrieval_metrics(
        retrieved_ids, relevant, k_values, graded=grades
    )


def run_retrieval_eval(
    dataset: EvalDataset,
    config: EvalConfig,
) -> Dict[str, Any]:
    services = get_eval_services()
    per_query_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, float]] = []

    for case in dataset.cases:
        if not case.document_ids:
            per_query_rows.append(
                {
                    "case_id": case.id,
                    "skipped": True,
                    "reason": "missing document_ids",
                }
            )
            continue

        hits, timing = retrieve_for_eval(
            query=case.question,
            document_ids=case.document_ids,
            embedding_service=services["embedding"],
            vector_store=services["vector_store"],
            keyword_service=services["keyword"],
            reranker_service=services["reranker"] if config.enable_reranker else None,
            enable_keyword=config.enable_keyword,
            enable_reranker=config.enable_reranker,
            initial_top_k=config.initial_top_k,
            rerank_top_n=config.rerank_top_n,
            vector_weight=float(settings.HYBRID_VECTOR_WEIGHT),
            keyword_weight=float(settings.HYBRID_KEYWORD_WEIGHT),
            keyword_top_k=int(settings.KEYWORD_TOP_K),
        )

        retrieved_ids = chunk_ids_from_hits(hits)
        scores = _score_case(case, hits, config.k_values)
        metric_rows.append(scores)

        per_query_rows.append(
            {
                "case_id": case.id,
                "question": case.question,
                "document_ids": case.document_ids,
                "label_mode": "document" if case.uses_document_level_labels() else "chunk",
                "retrieved_chunk_ids": retrieved_ids[: max(config.k_values)],
                "metrics": scores,
                "latency_ms": timing.to_dict(),
                "num_hits": len(hits),
            }
        )

    aggregate = aggregate_retrieval_metrics(metric_rows)

    return {
        "eval_type": "retrieval",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset.version,
        "num_cases": len(dataset.cases),
        "num_scored": len(metric_rows),
        "config": {
            "enable_reranker": config.enable_reranker,
            "enable_keyword": config.enable_keyword,
            "initial_top_k": config.initial_top_k,
            "k_values": config.k_values,
        },
        "aggregate_metrics": aggregate,
        "per_query": per_query_rows,
    }


def write_report(result: Dict[str, Any], output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"retrieval_{ts}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path
