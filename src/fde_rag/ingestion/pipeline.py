import hashlib
from dataclasses import dataclass
from typing import Any

from fde_rag.clients.ollama import OllamaClient
from fde_rag.contracts.documents import Chunk
from fde_rag.ingestion.chunker import chunk_markdown
from fde_rag.storage.sqlite_store import SqliteStore

@dataclass(frozen=True)
class IngestReport:
    tenant_id: str
    doc_id: str
    total_chunks:int
    embedded_chunks: int
    acl_synced_chunks: int
    pruned_chunks: int

class IngestionPipeline:
    def __init__(self, store: SqliteStore, ollama: OllamaClient, max_chars: int=450)-> None:
        self.store = store
        self.ollama = ollama
        self.max_chars = max_chars

    @staticmethod
    def _chunk_hash(doc_id: str, section: str, text: str)-> str:
        payload = f"[{doc_id} | {section}]\n{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def ingest_markdown(
            self,
            tenant_id:str,
            doc_id: str,
            markdown_text: str,
            allowed_roles: list[str],
            metadata: dict[str, Any] | None=None,
    )-> IngestReport:
        if not tenant_id.strip() or not doc_id.strip():
            raise ValueError("tenant_id and doc_id must be non-empty.")
        roles = frozenset(r.strip() for r in allowed_roles if r.strip())
        if not roles:
            raise ValueError("At least on allowed role is required.")

        meta = dict(metadata or {})
        sections = chunk_markdown(markdown_text,max_chars=self.max_chars)
        existing_hashes = self.store.get_existing_hashes(tenant_id, doc_id)

        embed_count = 0
        acl_synced_count=0

        with self.store.conn:
            for idx, sec in enumerate(sections):
                digest = self._chunk_hash(doc_id, sec.section, sec.text)
                if existing_hashes.get(idx) == digest:
                    self.store.update_acl_only(tenant_id, doc_id, idx, roles, meta)
                    acl_synced_count+=1
                    continue
                enriched = f"[{doc_id} | {sec.section}]\n{sec.text}"
                vec = self.ollama.embed(enriched)
                chunk = Chunk(
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    chunk_id=idx,
                    section=sec.section,
                    text= sec.text,
                    content_hash= digest,
                    allowed_roles=roles,
                    metadata=meta,
                )
                self.store.upsert_chunk(chunk, vec)
                embed_count+=1

            pruned = self.store.prune_tail_chunks(tenant_id, doc_id, len(sections))
            self.store.sync_fts_doc(tenant_id, doc_id)

        return IngestReport(
            tenant_id=tenant_id,
            doc_id=doc_id,
            total_chunks=len(sections),
            embedded_chunks=embed_count,
            acl_synced_chunks=acl_synced_count,
            pruned_chunks=pruned,
        )
            