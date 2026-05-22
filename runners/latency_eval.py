"""Latency profiling over the eval dataset."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from app.config import settings

from eval.config import EvalConfig
from eval.dataset.loader import EvalDataset
from eval.metrics.latency import summarize_stage_latencies
from eval.pipeline.rag_answer import generate_answer_for_eval
from eval.pipeline.retrieve import retrieve_for_eval
from eval.runners._services import get_eval_services


def run_latency_eval(dataset: EvalDataset, config: EvalConfig) -> Dict[str, Any]:
    services = get_eval_services()
    rows: List[Dict[str, float]] = []
    per_query: List[Dict[str, Any]] = []

    cases = [c for c in dataset.cases if c.document_ids]
    # Warmup
    for _ in range(max(0, config.latency_warmup)):
        if cases:
            c = cases[0]
            retrieve_for_eval(
                query=c.question,
                document_ids=c.document_ids,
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

    for case in cases:
        hits, ret_timing = retrieve_for_eval(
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
        combined = dict(ret_timing.to_dict())

        if config.run_generation_eval and hits:
            _, ans_timing = generate_answer_for_eval(
                services["llm"],
                case.question,
                hits,
                max_chunks=config.max_context_chunks_for_answer,
            )
            combined.update(ans_timing.to_dict())
            total = sum(combined.values())
            combined["total_ms"] = round(total, 2)

        rows.append(combined)
        per_query.append({"case_id": case.id, "latency_ms": combined})

    stage_stats = summarize_stage_latencies(rows)
    summary = {
        stage: {
            "count": s.count,
            "mean_ms": round(s.mean_ms, 2),
            "p50_ms": round(s.p50_ms, 2),
            "p95_ms": round(s.p95_ms, 2),
            "min_ms": round(s.min_ms, 2),
            "max_ms": round(s.max_ms, 2),
        }
        for stage, s in stage_stats.items()
    }

    return {
        "eval_type": "latency",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_cases": len(cases),
        "stage_summary": summary,
        "per_query": per_query,
    }


def write_latency_report(result: Dict[str, Any], output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"latency_{ts}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path
