import json
import sqlite3
from pathlib import Path
from typing import Any

from fde_rag.contracts.auth import AuthContext
from fde_rag.contracts.documents import Chunk
from fde_rag.storage.audit import AuditLogger

class DimensionMismatchError(ValueError):
    """Raised when incoming embeddings do not match the tenant's recorded index fingerprint."""

class SqliteStore:
    def __init__(self, db_path: str, embed_model: str)->None:
        self.db_path = db_path
        self.embed_model = embed_model
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.audit = AuditLogger(self.conn)
        self._init_schema()

    def _init_schema(self)->None:
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                tenant_id TEXT PRIMARY KEY,
                embed_model TEXT NOT NULL,
                embedding_dim INTEGER NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
            tenant_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            chunk_id INTEGER NOT NULL,
            section TEXT NOT NULL,
            text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            allowed_roles_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, doc_id, chunk_id)
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc ON chunks (tenant_id, doc_id)"
        )

        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts(
            tenant_id UNINDEXED,
            doc_id UNINDEXED,
            chunk_id UNINDEXED,
            section,
            text, 
            tokenize = 'porter unicode61'
            )
            """
        )
        self.audit.ensure_schema()
        self.conn.commit()

    def assert_or_record_fingerprint(self, tenant_id: str, embedding_dim: int)-> None:
        row = self.conn.execute(
            "SELECT embed_model, embedding_dim FROM index_meta WHERE tenant_id = ?",
            (tenant_id,),
        ).fetchone()

        if row is None:
            self.conn.execute(
                "INSERT INTO index_meta (tenant_id, embed_model, embedding_dim) VALUES (?,?,?)",
                (tenant_id, self.embed_model, embedding_dim),
            )
            return
        recorded_model, recorded_dim = row[0], int(row[1])
        if recorded_dim != embedding_dim or recorded_model != self.embed_model:
            raise DimensionMismatchError(
                f"Fingerprint mismatch for tenant={tenant_id!r}: "
                f"stored=({recorded_model}, dim={recorded_dim}), "
                f"incoming=({self.embed_model}, dim={embedding_dim})"
            )

    def get_existing_hashes(self, tenant_id: str,doc_id: str)-> dict[int, str]:
        rows = self.conn.execute(
            "SELECT chunk_id, content_hash FROM chunks WHERE tenant_id=? AND doc_id=?",
            (tenant_id, doc_id),
        ).fetchall()
        return {int(chunk_id): content_hash for chunk_id, content_hash in rows}

    def sync_fts_doc(self, tenant_id: str, doc_id: str)-> None:
        self.conn.execute(
            "DELETE FROM chunks_fts WHERE tenant_id = ? AND doc_id = ?",
            (tenant_id, doc_id),
        )

        rows = self.conn.execute(
            "SELECT chunk_id, section,text FROM chunks WHERE tenant_id =? AND doc_id=?",
            (tenant_id, doc_id),
        ).fetchall()

        for chunk_id, section, text in rows:
            self.conn.execute(
                """
                INSERT INTO chunks_fts (tenant_id, doc_id, chunk_id, section, text)
                VALUES (?,?,?,?,?)
                """,
                (tenant_id, doc_id, chunk_id, section,text),
            )

    def upsert_chunk(self, chunk:Chunk, embedding: list[float])-> None:
        self.assert_or_record_fingerprint(chunk.tenant_id, len(embedding))
        self.conn.execute(
            """
            INSERT OR REPLACE INTO chunks (
            tenant_id, doc_id, chunk_id, section, text, 
            content_hash, allowed_roles_json, metadata_json, embedding_json
            ) VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
             chunk.tenant_id,
             chunk.doc_id,
             chunk.chunk_id,
             chunk.section,
             chunk.section,
             chunk.text,
             chunk.content_hash,
             json.dumps(sorted(chunk.allowed_roles)),
             json.dumps(chunk.metadata),
             json.dumps(embedding),
            ),
        )

    def update_acl_only(
            self,
            tenant_id: str,
            doc_id: str,
            chunk_id: int,
            allowed_roles: frozenset[str],
            metadata: dict[str, Any],
    )->None:
        self.conn.execute(
            """
            UPDATE chunks
            SET allowed_roles_json =?, metadata_json=?
            WHERE tenant_id=? AND doc_id = ? AND chunk_id =?
            """,
            (
                json.dumps(sorted(allowed_roles)),
                json.dumps(metadata),
                tenant_id,
                doc_id,
                chunk_id,
            ),
        )


    def prune_tail_chunks(self, tenant_id: str, doc_id: str, keep_from_id: int)->int:
        curr = self.conn.execute(
            "DELETE FROM chunks WHERE tenant_id =? AND doc_id=? AND chunk_id >= ?",
            (tenant_id, doc_id, keep_from_id),
        )
        return curr.rowcount

    def update_doc_roles(self, tenant_id: str, doc_id: str, new_roles: list[str])->int:
        if not new_roles:
            return self.delete_doc(tenant_id, doc_id)
        with self.conn:
            cur = self.conn.execute(
                "UPDATE chunks SET allowed_roles_json=? WHERE tenant_id=? AND doc_id=?",
                (json.dumps(sorted(set(new_roles))), tenant_id, doc_id),
            )
            self.sync_fts_doc(tenant_id, doc_id)
            return cur.rowcount

    def delete_doc(self, tenant_id:str, doc_id: str)-> int:
        with self.conn:
            cur= self.conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND doc_id=?",
                (tenant_id, doc_id),
            )
            self.conn.execute(
                "DELETE FROM chunks_fts WHERE tenant_id=? AND doc_id=?",
                (tenant_id, doc_id),
            )
            return cur.rowcount


    def fetch_authorized_candidates(
            self,
            auth: AuthContext,
            filters: dict[str, Any] |None = None,
    )-> list[tuple[Chunk, list[float]]]:
        rows = self.conn.execute(
            """
              SELECT tenant_id, doc_id, chunk_id, section, text,
              content_hash, allowed_roles_json, metadata_json, embedding_json
              FROM chunks
              WHERE tenant_id = ?
            """,
            (auth.tenant_id),
        ).fetchall()

        results: list[tuple[Chunk, list[float]]] = []

        for ( row_tenant, doc_id, chunk_id, section,text, content_hash, roles_json, meta_json, emb_json,) in rows:
            if row_tenant != auth.tenant_id:
                continue
            allowed = frozenset(json.loads(roles_json))
            if not auth.allows(allowed):
                continue

            meta= json.loads(meta_json)
            if filters and not all(meta.get(k) == v for k, v in filters.items()):
                continue

            chunk= Chunk(
                tenant_id=row_tenant,
                doc_id=doc_id,
                chunk_id=int(chunk_id),
                section=section,
                text=text,
                content_hash=content_hash,
                allowed_roles=allowed,
                metadata=meta,
            )

            results.append((Chunk, json.loads(emb_json)))
        return results

    def close(self)->None:
        self.conn.close()
