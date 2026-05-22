"""End-to-end RAG eval: retrieval + answer + LLM-judge quality scores."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from app.config import get_completion_client_config

from eval.config import EvalConfig
from eval.dataset.loader import EvalDataset
from eval.metrics.generation import GenerationScores, judge_answer_quality
from eval.metrics.retrieval import aggregate_retrieval_metrics
from eval.pipeline.rag_answer import generate_answer_for_eval
from eval.pipeline.retrieve import chunk_ids_from_hits, retrieve_for_eval
from eval.runners.retrieval_eval import _score_case
from eval.runners._services import get_eval_services


def run_rag_eval(dataset: EvalDataset, config: EvalConfig) -> Dict[str, Any]:
    services = get_eval_services()
    llm = services["llm"]
    _, judge_model, _ = get_completion_client_config()

    retrieval_rows: List[Dict[str, float]] = []
    generation_rows: List[Dict[str, float]] = []
    per_query: List[Dict[str, Any]] = []

    for case in dataset.cases:
        if not case.document_ids:
            per_query.append({"case_id": case.id, "skipped": True, "reason": "missing document_ids"})
            continue

        from app.config import settings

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

        ret_metrics = _score_case(case, hits, config.k_values)
        retrieval_rows.append(ret_metrics)

        answer = ""
        gen_scores: Dict[str, float] = {}
        gen_detail: Dict[str, Any] = {}
        ans_timing: Dict[str, float] = {}

        if config.run_generation_eval and hits:
            answer, ans_timing_obj = generate_answer_for_eval(
                llm,
                case.question,
                hits,
                max_chunks=config.max_context_chunks_for_answer,
            )
            ans_timing = ans_timing_obj.to_dict()

            context_excerpt = "\n\n".join(
                (h.get("text") or "")[:800] for h in hits[: config.max_context_chunks_for_answer]
            )

            if config.run_faithfulness or config.run_answer_relevance:
                judged: GenerationScores = judge_answer_quality(
                    llm.client,
                    judge_model,
                    question=case.question,
                    context_excerpt=context_excerpt,
                    answer=answer,
                    reference_answer=case.reference_answer,
                )
                gen_scores = {
                    "faithfulness": judged.faithfulness,
                    "answer_relevance": judged.answer_relevance,
                    "hallucination_rate": judged.hallucination_rate,
                }
                gen_detail = judged.raw
                generation_rows.append(gen_scores)

        per_query.append(
            {
                "case_id": case.id,
                "question": case.question,
                "retrieved_chunk_ids": chunk_ids_from_hits(hits)[: max(config.k_values)],
                "retrieval_metrics": ret_metrics,
                "answer_preview": (answer[:500] + "...") if len(answer) > 500 else answer,
                "generation_metrics": gen_scores,
                "generation_detail": gen_detail,
                "latency_ms": {**ret_timing.to_dict(), **ans_timing},
            }
        )

    result: Dict[str, Any] = {
        "eval_type": "rag",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset.version,
        "num_cases": len(dataset.cases),
        "aggregate_retrieval": aggregate_retrieval_metrics(retrieval_rows),
        "aggregate_generation": {},
        "per_query": per_query,
    }

    if generation_rows:
        keys = generation_rows[0].keys()
        result["aggregate_generation"] = {
            k: sum(r[k] for r in generation_rows) / len(generation_rows) for k in keys
        }
        result["aggregate_generation"]["hallucination_rate_mean"] = result["aggregate_generation"].get(
            "hallucination_rate", 0.0
        )

    return result


def write_rag_report(result: Dict[str, Any], output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"rag_{ts}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path
