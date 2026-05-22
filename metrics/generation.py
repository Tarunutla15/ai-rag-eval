"""
Generation quality metrics via LLM-as-judge (faithfulness, relevance, hallucination proxy).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class GenerationScores:
    faithfulness: float  # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    hallucination_rate: float  # 1 - faithfulness (binary claim proxy)
    raw: Dict[str, Any]


def _extract_json(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _clip01(val: Any) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))


def judge_answer_quality(
    llm_client,
    model: str,
    *,
    question: str,
    context_excerpt: str,
    answer: str,
    reference_answer: Optional[str] = None,
) -> GenerationScores:
    """
    Score generated answer against retrieved context using the completion LLM.
    """
    ref_block = ""
    if reference_answer and reference_answer.strip():
        ref_block = f"\nReference answer (gold):\n{reference_answer.strip()}\n"

    prompt = f"""You are an evaluator for a RAG (retrieval-augmented generation) system.

Score the ASSISTANT ANSWER on two dimensions from 0.0 to 1.0:

1. faithfulness: Are all factual claims in the answer supported by the CONTEXT? 
   Penalize invented facts, wrong numbers, or content not in context.
2. answer_relevance: Does the answer address the USER QUESTION using the context?

Return ONLY valid JSON:
{{
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "unsupported_claims": ["optional short list of hallucinated claims, max 3 items"]
}}

USER QUESTION:
{question.strip()}

CONTEXT:
{context_excerpt[:12000]}

ASSISTANT ANSWER:
{answer.strip()}
{ref_block}"""

    response = llm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=400,
    )
    text = (response.choices[0].message.content or "").strip()
    data = _extract_json(text) or {}

    faith = _clip01(data.get("faithfulness"))
    rel = _clip01(data.get("answer_relevance"))
    unsupported = data.get("unsupported_claims") or []
    if isinstance(unsupported, list) and len(unsupported) > 0 and faith >= 0.99:
        faith = 0.5

    return GenerationScores(
        faithfulness=faith,
        answer_relevance=rel,
        hallucination_rate=round(1.0 - faith, 4),
        raw={"judge_response": data, "unsupported_claims": unsupported},
    )
