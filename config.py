"""Evaluation defaults (override via CLI flags or env)."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EvalConfig:
    """Runtime configuration for eval runners."""

    dataset_path: str = "eval/dataset/example.json"
    output_dir: str = "eval/reports"
    k_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10])

    # Retrieval
    enable_reranker: bool = False
    enable_keyword: bool = True
    initial_top_k: int = 45
    rerank_top_n: int = 12

    # Generation (LLM-as-judge; costs API tokens)
    run_generation_eval: bool = True
    run_faithfulness: bool = True
    run_answer_relevance: bool = True
    max_context_chunks_for_answer: int = 8

    # Latency
    run_latency: bool = True
    latency_warmup: int = 1

    # Chunking comparison (optional second dataset path)
    chunking_dataset_path: Optional[str] = None
