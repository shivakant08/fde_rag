from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen=True)
class Chunk:
    tenant_id: str
    doc_id: str
    chunk_id: int
    section: str
    text: str
    content_hash: str
    allowed_roles: frozenset[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ref(self)-> str:
        return f"{self.doc_id}#c{self.chunk_id}"


@dataclass(frozen=True)
class ScoredHit:
    chunk: Chunk
    dense_score: float|None = None
    bm25_score : float |None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

