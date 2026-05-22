"""Lazy-init production services for eval (same as chat/upload)."""
from __future__ import annotations

from typing import Optional

from app.config import settings, get_completion_client_config
from app.services.embedding import EmbeddingService
from app.services.llm import LLMService
from app.services.reranker import RerankerService
from app.services.keyword_search import get_keyword_search_service
from app.api.routes.upload import get_vector_store

_embedding: Optional[EmbeddingService] = None
_llm: Optional[LLMService] = None
_reranker: Optional[RerankerService] = None


def get_embedding_service() -> EmbeddingService:
    global _embedding
    if _embedding is None:
        _embedding = EmbeddingService(
            api_key=settings.OPENAI_API_KEY,
            model=settings.OPENAI_EMBEDDING_MODEL,
        )
    return _embedding


def get_llm_service() -> LLMService:
    global _llm
    if _llm is None:
        key, model, base_url = get_completion_client_config()
        _llm = LLMService(api_key=key, model=model, base_url=base_url)
    return _llm


def get_reranker_service() -> RerankerService:
    global _reranker
    if _reranker is None:
        key, model, base_url = get_completion_client_config()
        _reranker = RerankerService(api_key=key, model=model, base_url=base_url)
    return _reranker


def get_eval_services():
    return {
        "embedding": get_embedding_service(),
        "vector_store": get_vector_store(),
        "keyword": get_keyword_search_service(),
        "reranker": get_reranker_service(),
        "llm": get_llm_service(),
    }
