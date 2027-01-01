import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from fde_rag.contracts.auth import AuthContext

class AuditLogger:
    def __init__(self, conn: sqlite3.Connection)->None:
        self.conn = conn


    def ensure_schema(self)-> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
            query_id TEXT PRIMARY KEY,
            ts_utc TEXT NOT NULL,
            user_id TEXT NOT NULL,
            tenant_id TEXT NOT NULL,
            roles_json TEXT NOT NULL,
            filters_json TEXT NOT NULL,
            returned_refs_json TEXT NOT NULL,
            retrieval_empty INTEGER NOT NULL,
            answer-abstained INTEGER NOT NULL,
            latency_ms REAL NOT NULL
            )
            """
        )

    def record_query(
            self,
            auth: AuthContext,
            filters: dict[str, Any]| None,
            returned_refs: list[str],
            retrieval_empty: bool,
            answer_abstained: bool,
            latency_ms: float,
    )->str:
        query_id = str(uuid.uuid4())
        self.conn.execute(
            """
            INSERT INTO audit_log (
            query_id, ts_utc, user_id, tenant_id, roles_json, filters_json, returned_refs_json, retrieval_empty, answer_abstained, latency_ms
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                query_id,
                datetime.now(timezone.utc).isoformat(),
                auth.user_id,
                auth.tenant_id,
                json.dumps(sorted(auth.roles)),
                json.dumps(filters or {}),
                json.dumps(returned_refs),
                int(retrieval_empty),
                int(answer_abstained),
                round(latency_ms, 2),
            )
        )
        return query_id