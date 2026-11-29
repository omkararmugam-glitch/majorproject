"""The selected site, its artifact namespace, and the key every cached read carries.

Every ``st.cache_data`` / ``st.cache_resource`` function in the app takes a :class:`SiteKey` argument:
``(site_id, model_version, corpus_version, artifact_mtime)``. Switching site, retraining, rebuilding the corpus or
rewriting any file in ``artifacts/sites/<site_id>/`` changes the key, so a cached value can never outlive what it was
computed from. The key itself is computed uncached, from the files.

Session state that holds a result is per site too: :func:`skey` names a slot inside the selected site's namespace, so
a value produced for one site is never shown for another.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple, Optional

import streamlit as st

from src.config import CFG

SITE_KEY = "site_id"
# Nothing selected yet: a namespace that holds no artifacts, so every surface shows its empty state. There is no
# default site: a session starts with none chosen.
NO_SITE = "__no_site__"


class SiteKey(NamedTuple):
    site_id: str
    model_version: str
    corpus_version: str
    artifact_mtime: float


def selected_site() -> str:
    return st.session_state.get(SITE_KEY) or NO_SITE


def has_selection() -> bool:
    return selected_site() != NO_SITE


def site_dir(site_id: Optional[str] = None) -> Path:
    """``artifacts/sites/<site_id>/``: everything this site owns (models, site.json, its reports and figures)."""
    return CFG.MODELS_DIR / (site_id or selected_site())


def site_file(name: str, site_id: Optional[str] = None) -> Path:
    return site_dir(site_id) / name


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def artifact_mtime(site_id: Optional[str] = None) -> float:
    """Newest write in the site's namespace. Sub-directories count by their own mtime, which moves when a file in
    them is added or removed."""
    best = 0.0
    try:
        with os.scandir(site_dir(site_id)) as it:
            for entry in it:
                best = max(best, entry.stat().st_mtime)
    except OSError:
        pass
    return best


def model_version(site_id: Optional[str] = None) -> str:
    for name in ("conditional_env", "conditional_env_time"):
        p = site_file(f"{name}.json", site_id)
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            return f"v{m.get('model_version', '?')}, trained {str(m.get('trained_at', ''))[:10]}"
    return "no trained model"


def corpus_meta() -> dict:
    p = CFG.KB_INDEX_META
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"docs": meta.get("n_docs"), "chunks": meta.get("n_chunks"), "built": meta.get("built_at", ""),
            "embed": meta.get("embed_model", "")}


def corpus_version() -> str:
    c = corpus_meta()
    if not c["docs"]:
        return "index not built"
    return f"{c['docs']} docs, {c['chunks']:,} chunks, index {c['built'][:10]}"


def key(site_id: Optional[str] = None) -> SiteKey:
    sid = site_id or selected_site()
    return SiteKey(sid, model_version(sid), corpus_version(), artifact_mtime(sid))


def skey(name: str, site_id: Optional[str] = None) -> str:
    """A session-state slot that belongs to one site."""
    return f"{name}@{site_id or selected_site()}"
