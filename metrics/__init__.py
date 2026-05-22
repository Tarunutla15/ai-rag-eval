"""Metric primitives for RAG evaluation."""

from eval.metrics.retrieval import (
    aggregate_retrieval_metrics,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from eval.metrics.generation import (
    GenerationScores,
    judge_answer_quality,
)
from eval.metrics.latency import LatencyStats, summarize_latencies
from eval.metrics.chunking import ChunkingStats, summarize_chunks_for_document

__all__ = [
    "precision_at_k",
    "recall_at_k",
    "hit_rate_at_k",
    "mrr",
    "ndcg_at_k",
    "aggregate_retrieval_metrics",
    "GenerationScores",
    "judge_answer_quality",
    "LatencyStats",
    "summarize_latencies",
    "ChunkingStats",
    "summarize_chunks_for_document",
]
