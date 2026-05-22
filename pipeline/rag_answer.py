"""Full RAG answer generation for generation-quality evaluation."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from eval.metrics.latency import TimedStages


def generate_answer_for_eval(
    llm_service,
    query: str,
    context_chunks: List[Dict[str, Any]],
    *,
    max_chunks: int = 8,
) -> Tuple[str, TimedStages]:
    timing = TimedStages()
    chunks = context_chunks[:max_chunks]
    t0 = time.perf_counter()
    answer = llm_service.generate_response(
        query=query,
        context_chunks=chunks,
        chat_history=None,
        available_technologies=None,
        attached_figures=None,
    )
    timing.set("llm_answer", time.perf_counter() - t0)
    return (answer or "").strip(), timing
