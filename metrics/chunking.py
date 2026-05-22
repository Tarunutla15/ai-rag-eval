"""
Chunking evaluation helpers.

Compare ingest chunk statistics across configurations (offline).
Full chunking A/B requires re-ingest; this module summarizes chunk counts from DB.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ChunkingStats:
    document_id: str
    chunk_count: int
    avg_chars: float
    max_chars: int
    min_chars: int


def summarize_chunks_for_document(rows: List[Dict[str, Any]]) -> Optional[ChunkingStats]:
    """rows: list of {retrieval_text or text, document_id} from chunk store."""
    if not rows:
        return None
    lengths = [len((r.get("retrieval_text") or r.get("text") or "")) for r in rows]
    doc_id = (rows[0].get("document_id") or "").strip()
    return ChunkingStats(
        document_id=doc_id,
        chunk_count=len(lengths),
        avg_chars=sum(lengths) / len(lengths),
        max_chars=max(lengths),
        min_chars=min(lengths),
    )


def chunking_stats_to_dict(stats: ChunkingStats) -> Dict[str, Any]:
    return {
        "document_id": stats.document_id,
        "chunk_count": stats.chunk_count,
        "avg_chars": round(stats.avg_chars, 1),
        "max_chars": stats.max_chars,
        "min_chars": stats.min_chars,
    }
