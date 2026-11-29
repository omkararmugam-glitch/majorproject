"""A site's cleaned record, by site_id. There is no default record: every read names the site.

``site.json`` may name where the record lives (``clean_record`` / ``clean_mapping``, project-relative); otherwise it is
``artifacts/sites/<site_id>/clean_dataset.parquet`` with ``column_mapping.json`` beside it (written by
``src.ingestion.train``). Persisted in the dataset's own column names, read back in canonical names, tagged MEASURED.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT

CLEAN_FILE = "clean_dataset.parquet"
MAPPING_FILE = "column_mapping.json"


def record_paths(site_id: str) -> tuple[Path, Path]:
    from src.registry import site_dir, site_metadata
    meta = site_metadata(site_id)
    d = site_dir(site_id)
    rec = PROJECT_ROOT / meta["clean_record"] if meta.get("clean_record") else d / CLEAN_FILE
    mp = PROJECT_ROOT / meta["clean_mapping"] if meta.get("clean_mapping") else d / MAPPING_FILE
    return rec, mp


def has_record(site_id: str) -> bool:
    try:
        return record_paths(site_id)[0].exists()
    except KeyError:
        return False


@lru_cache(maxsize=16)
def _load(site_id: str, mtime: float) -> pd.DataFrame:
    from src.cleaning.provenance import Provenance, tag
    from src.schema import ColumnMapping
    rec, mp = record_paths(site_id)
    m = ColumnMapping.load(mp)
    return tag(m.rename_to_canonical(pd.read_parquet(rec)), Provenance.MEASURED)


def load_site_clean(site_id: str) -> pd.DataFrame:
    """``site_id``'s cleaned record in canonical names (cache keyed on the site and the file's mtime)."""
    rec, _ = record_paths(site_id)
    if not rec.exists():
        raise FileNotFoundError(f"site {site_id!r} has no cleaned record at {rec}")
    return _load(site_id, rec.stat().st_mtime).copy()


def labels(site_id: str) -> dict:
    """How evidence names this site's record and models. A site may declare its own ``evidence_labels`` in site.json
    (the frozen evaluation site declares the exact wording its cached prompts used); otherwise every label names the
    site id. Either way the dataset is named: no evidence item speaks of "the data" without saying whose."""
    from src.registry import site_metadata
    default = {"record": f"site {site_id}'s cleaned record", "dataset": f"site {site_id}'s cleaned record",
               "model_suffix": f"@{site_id}"}
    try:
        own = site_metadata(site_id).get("evidence_labels") or {}
    except KeyError:
        own = {}
    return {**default, **own}


def split_model_name(model_name: str) -> tuple[str, str | None]:
    """``conditional_env@site`` -> (``conditional_env``, ``site``)."""
    base, _, site = model_name.partition("@")
    return base, (site or None)
