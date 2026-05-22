"""Load and validate evaluation datasets."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


@dataclass
class EvalCase:
    id: str
    question: str
    document_ids: List[str] = field(default_factory=list)
    relevant_chunk_ids: List[str] = field(default_factory=list)
    relevant_document_ids: List[str] = field(default_factory=list)
    chunk_relevance_grades: Dict[str, float] = field(default_factory=dict)
    reference_answer: Optional[str] = None
    tags: List[str] = field(default_factory=list)

    def resolved_relevant_chunk_ids(self) -> Set[str]:
        return {str(c).strip() for c in self.relevant_chunk_ids if str(c).strip()}

    def resolved_relevant_document_ids(self) -> Set[str]:
        docs = set(self.document_ids) | set(self.relevant_document_ids)
        return {str(d).strip() for d in docs if str(d).strip()}

    def uses_document_level_labels(self) -> bool:
        return bool(self.resolved_relevant_document_ids()) and not self.resolved_relevant_chunk_ids()


@dataclass
class EvalDataset:
    version: str
    cases: List[EvalCase]
    description: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "EvalDataset":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {p}\n"
                "Create eval/dataset/my_benchmark.json or pass --dataset with a space, e.g.\n"
                "  --dataset ../eval/dataset/my_benchmark.json"
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        cases = []
        for item in raw.get("cases") or []:
            cases.append(
                EvalCase(
                    id=str(item.get("id") or "").strip() or f"case-{len(cases)}",
                    question=str(item.get("question") or "").strip(),
                    document_ids=list(item.get("document_ids") or []),
                    relevant_chunk_ids=list(item.get("relevant_chunk_ids") or []),
                    relevant_document_ids=list(item.get("relevant_document_ids") or []),
                    chunk_relevance_grades={
                        str(k): float(v)
                        for k, v in (item.get("chunk_relevance_grades") or {}).items()
                    },
                    reference_answer=(item.get("reference_answer") or None),
                    tags=list(item.get("tags") or []),
                )
            )
        if not cases:
            raise ValueError(f"No cases in dataset: {p}")
        return cls(
            version=str(raw.get("version") or "1"),
            cases=cases,
            description=str(raw.get("description") or ""),
        )

    def filter_tags(self, tags: Optional[List[str]]) -> "EvalDataset":
        if not tags:
            return self
        want = {t.lower() for t in tags}
        filtered = [c for c in self.cases if want & {t.lower() for t in c.tags}]
        return EvalDataset(version=self.version, cases=filtered, description=self.description)
