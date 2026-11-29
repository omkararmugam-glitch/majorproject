"""Hashes that prove the move changed nothing: the file SHA-256 (as lock_manifest.json does for model files) and a
content SHA-256 over column names, dtypes and every value, row for row."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_sha256(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([[c, str(t)] for c, t in df.dtypes.items()]).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    h.update(str(len(df)).encode())
    return h.hexdigest()


def rerun_frozen(site_id: str) -> dict:
    """Run the cleaner with ``site_id``'s frozen rule version over its raw workbook (not the interim cache), write the
    parquet exactly as save_clean would, and hash it against the committed artifact."""
    from src.cleaning.record import frozen_clean
    from src.config import CFG
    from src.ingest import check_bundled_mapping, load_raw, prepare
    raw = load_raw(use_cache=False)
    mapping = check_bundled_mapping(raw)
    df, _ = prepare(raw, mapping)
    out, _ = frozen_clean(df, mapping, site_id)
    fresh = mapping.rename_to_source(out)
    tmp = Path(tempfile.mkdtemp()) / "clean_dataset.parquet"
    fresh.to_parquet(tmp, index=False)
    committed = pd.read_parquet(CFG.CLEAN_PARQUET)
    r = {"committed_file_sha256": file_sha256(CFG.CLEAN_PARQUET), "layer_file_sha256": file_sha256(tmp),
         "committed_content_sha256": content_sha256(committed), "layer_content_sha256": content_sha256(fresh),
         "rows": len(fresh), "columns": len(fresh.columns)}
    r["identical_bytes"] = r["committed_file_sha256"] == r["layer_file_sha256"]
    r["identical_content"] = r["committed_content_sha256"] == r["layer_content_sha256"]
    return r
