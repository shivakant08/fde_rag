from dataclasses import dataclass

@dataclass(frozen=True)
class StageTimings:
    auth_ms: float= 0.0
    lexical_ms: float= 0.0
    embed_ms: float = 0.0
    dense_ms: float= 0.0
    fusion_ms: float= 0.0
    rerank_ms: float= 0.0
    gen_ms: float= 0.0

    @property
    def total_ms(self)-> float:
        return (
            self.auth_ms
            + self.lexical_ms
            + self.embed_ms
            + self.dense_ms
            + self.fusion_ms
            + self.rerank_ms
            + self.gen_ms
        )

@dataclass(frozen=True)
class QueryTrace:
    query_id: str
    tenant_id: str
    returned_refs: tuple[str, ...]
    cited_refs: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    retrieval_empty: bool
    answer_abstained: bool
    timings: StageTimings

    