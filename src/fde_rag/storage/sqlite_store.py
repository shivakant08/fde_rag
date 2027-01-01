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