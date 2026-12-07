"""Vector stores: exact inner-product search over L2-normalised vectors (= cosine).

* ``faiss``: ``IndexFlatIP`` (exact) when ``faiss`` imports.
* ``numpy``: one mat-vec; used when FAISS is not installed. At this corpus size (about a hundred chunks) both are
  exact and give identical rankings.
* ``pgvector``: optional, behind ``vector_backend=pgvector`` and a DSN in the env var named by
  ``Settings.pgvector_dsn_env``. NOT exercised by the test suite (no PostgreSQL in the build environment).
"""
from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger("gridmind_rag.vector_store")


class NumpyStore:
    backend = "numpy"

    def __init__(self, vectors: np.ndarray):
        self.v = np.asarray(vectors, dtype=np.float32)

    def scores(self, q: np.ndarray) -> np.ndarray:
        """Cosine score of every stored vector (row order = chunk order)."""
        if len(self.v) == 0:
            return np.zeros(0, np.float32)
        return self.v @ np.asarray(q, dtype=np.float32)


class FaissStore(NumpyStore):
    backend = "faiss"

    def __init__(self, vectors: np.ndarray):
        import faiss
        super().__init__(vectors)
        self.index = faiss.IndexFlatIP(self.v.shape[1])
        if len(self.v):
            self.index.add(self.v)

    def scores(self, q: np.ndarray) -> np.ndarray:
        n = self.index.ntotal
        if n == 0:
            return np.zeros(0, np.float32)
        d, i = self.index.search(np.asarray(q, dtype=np.float32)[None, :], n)
        out = np.empty(n, dtype=np.float32)
        out[i[0]] = d[0]
        return out


class PgVectorStore(NumpyStore):
    """Mirror of the chunk vectors in a pgvector table; scores computed in PostgreSQL. Untested here."""
    backend = "pgvector"

    def __init__(self, vectors: np.ndarray, chunk_ids: list[str], dsn: str, table: str = "gridmind_chunks"):
        import psycopg
        super().__init__(vectors)
        self.ids = list(chunk_ids)
        self.dsn, self.table = dsn, table
        dim = self.v.shape[1]
        with psycopg.connect(dsn) as con:
            con.execute("CREATE EXTENSION IF NOT EXISTS vector")
            con.execute(f"CREATE TABLE IF NOT EXISTS {table} (chunk_id text PRIMARY KEY, embedding vector({dim}))")
            con.execute(f"DELETE FROM {table}")
            with con.cursor() as cur:
                cur.executemany(f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s::vector)",
                                [(cid, "[" + ",".join(f"{x:.6f}" for x in vec) + "]")
                                 for cid, vec in zip(self.ids, self.v, strict=False)])

    def scores(self, q: np.ndarray) -> np.ndarray:
        import psycopg
        qs = "[" + ",".join(f"{x:.6f}" for x in q) + "]"
        with psycopg.connect(self.dsn) as con:
            rows = con.execute(f"SELECT chunk_id, 1 - (embedding <=> %s::vector) FROM {self.table}", (qs,)).fetchall()
        pos = {cid: i for i, cid in enumerate(self.ids)}
        out = np.zeros(len(self.ids), np.float32)
        for cid, s in rows:
            if cid in pos:
                out[pos[cid]] = float(s)
        return out


def make_store(backend: str, vectors: np.ndarray, chunk_ids: list[str], dsn_env: str = "GRIDMIND_PGVECTOR_DSN"):
    if backend == "pgvector":
        dsn = os.environ.get(dsn_env, "")
        if not dsn:
            raise RuntimeError(f"vector_backend=pgvector needs a DSN in the environment variable {dsn_env}")
        return PgVectorStore(vectors, chunk_ids, dsn)
    if backend in ("auto", "faiss"):
        try:
            return FaissStore(vectors)
        except Exception as exc:
            if backend == "faiss":
                raise
            log.info("FAISS unavailable (%s); exact numpy search", type(exc).__name__)
    return NumpyStore(vectors)
