"""Audit log of every question answered by the RAG service (SQLAlchemy Core).

Backend: ``Settings.audit_db_url`` (PostgreSQL, e.g. ``postgresql+psycopg://user:pw@host/db``); when empty, SQLite
at ``data/rag_audit.db``. Only the SQLite path is exercised by the tests: no PostgreSQL server was available when
this was built.

Each row: timestamp (UTC), trace id, request id, question, answer, citations (JSON list of chunk ids), confidence
score and bucket, status, route, requires_human_approval, mode (live/mock), arm, LLM calls.

RETENTION: rows older than ``Settings.audit_retention_days`` (default 365) are deleted by ``purge`` /
``python -m gridmind_rag.cli audit-purge``. Run it on a schedule. The audit log holds the questions users typed;
treat it as operational records under the organisation's records policy (STD-GQS-100 clause 8.3 in the synthetic
corpus asks for AI outputs used for decisions to be kept for 3 years: set the retention to match the real policy).
API keys are never written to it.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from functools import lru_cache

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    select,
)

from gridmind_rag.config import Settings

log = logging.getLogger("gridmind_rag.audit")
META = MetaData()
AUDIT = Table(
    "gridmind_rag_audit", META,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("trace_id", String(32), nullable=False, index=True),
    Column("request_id", String(64)),
    Column("question", Text, nullable=False),
    Column("answer", Text),
    Column("citations", Text),
    Column("confidence", Float),
    Column("confidence_bucket", String(16)),
    Column("status", String(16)),
    Column("route", String(32)),
    Column("requires_human_approval", Boolean),
    Column("mode", String(8)),
    Column("arm", String(32)),
    Column("llm_calls", Integer),
)


@lru_cache(maxsize=4)
def engine_for(url: str):
    if url.startswith("sqlite:///"):
        from pathlib import Path
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    eng = create_engine(url, future=True, pool_pre_ping=True)
    META.create_all(eng)
    return eng


def backend(settings: Settings) -> str:
    return settings.audit_url().split(":", 1)[0]


def record(settings: Settings, result: dict, request_id: str | None = None) -> bool:
    """Write one row. Returns False (and logs) on failure: an audit outage must not lose the answer, but it is
    reported in the API response so it is visible."""
    try:
        conf = result.get("confidence") or {}
        row = {"created_at": datetime.now(UTC), "trace_id": result["trace_id"], "request_id": request_id,
               "question": result.get("question", ""), "answer": result.get("answer", ""),
               "citations": json.dumps([c["chunk_id"] for c in result.get("citations") or []]),
               "confidence": conf.get("score"), "confidence_bucket": conf.get("bucket"),
               "status": result.get("status"), "route": result.get("route"),
               "requires_human_approval": bool(result.get("requires_human_approval")), "mode": result.get("mode"),
               "arm": result.get("arm"), "llm_calls": (result.get("usage") or {}).get("llm_calls")}
        with engine_for(settings.audit_url()).begin() as con:
            con.execute(AUDIT.insert().values(**row))
        return True
    except Exception as exc:  # noqa: BLE001  database down / locked: reported, not raised
        log.error("audit write failed: %s", type(exc).__name__)
        return False


def recent(settings: Settings, limit: int = 20) -> list[dict]:
    with engine_for(settings.audit_url()).connect() as con:
        rows = con.execute(select(AUDIT).order_by(AUDIT.c.id.desc()).limit(limit)).mappings().all()
    return [dict(r) for r in rows]


def count(settings: Settings) -> int:
    with engine_for(settings.audit_url()).connect() as con:
        return int(con.execute(select(func.count()).select_from(AUDIT)).scalar_one())


def purge(settings: Settings, days: int | None = None) -> int:
    days = settings.audit_retention_days if days is None else days
    cutoff = datetime.now(UTC) - timedelta(days=days)
    with engine_for(settings.audit_url()).begin() as con:
        return int(con.execute(delete(AUDIT).where(AUDIT.c.created_at < cutoff)).rowcount or 0)
