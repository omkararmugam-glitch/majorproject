"""Read-only access to what the pipeline and the evaluation wrote, with the provenance of each read.

``@st.cache_data`` for parsed artifacts (keyed by path and modification time, so a rewritten file is re-read),
``@st.cache_resource`` for models and the index (loaded once per process). Nothing here computes a metric.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from app.components import fmt
from app.components import pipeline as P  # noqa: F401  (puts the project root on sys.path)
from src.config import CFG, PROJECT_ROOT

EVALUATION = PROJECT_ROOT / "artifacts" / "evaluation"
KB = PROJECT_ROOT / "data" / "knowledge_base"
FAMILY = {"A": "Generation physics", "B": "Problems and failures", "C": "Diagnosis and remedies",
          "D": "Forecasting and metrics", "E": "Technology", "F": "Grid", "G": "India"}


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def written(path: Path) -> str:
    """When a file was written, for provenance lines."""
    t = _mtime(path)
    return fmt.stamp(t) if t else "not written"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


@st.cache_data(show_spinner=False)
def _read_text(path: str, mtime: float) -> str:
    return Path(path).read_text(encoding="utf-8") if mtime else ""


def read_text(path: Path) -> str:
    return _read_text(str(path), _mtime(path))


def read_md(path: Path) -> str:
    """Markdown with blank lines between table rows collapsed, so tables render."""
    lines, out = read_text(path).splitlines(), []
    for i, ln in enumerate(lines):
        if ln.strip() == "" and out and out[-1].lstrip().startswith("|") and i + 1 < len(lines) \
                and lines[i + 1].lstrip().startswith("|"):
            continue
        out.append(ln)
    return "\n".join(out)


def read_json(path: Path) -> Optional[dict]:
    text = read_text(path)
    return json.loads(text) if text else None


# --------------------------------------------------------------------------- provenance facts
def run_commit() -> str:
    m = read_json(EVALUATION / "manifest.json") or {}
    return (m.get("commit") or "")[:7] or "unknown"


def run_model() -> str:
    return (read_json(EVALUATION / "manifest.json") or {}).get("model", CFG.LLM_MODEL)


@st.cache_data(show_spinner=False)
def _corpus(mtime: float) -> dict:
    meta = json.loads(CFG.KB_INDEX_META.read_text(encoding="utf-8")) if mtime else {}
    return {"docs": meta.get("n_docs"), "chunks": meta.get("n_chunks"), "built": meta.get("built_at", ""),
            "embed": meta.get("embed_model", "")}


def corpus() -> dict:
    return _corpus(_mtime(CFG.KB_INDEX_META))


def corpus_version() -> str:
    c = corpus()
    if not c["docs"]:
        return "index not built"
    return f"{c['docs']} docs, {fmt.count(c['chunks'])} chunks, index {c['built'][:10]}"


def model_version(site_id: str) -> str:
    try:
        m = P.model_metadata("conditional_env", None if site_id == CFG.DEFAULT_SITE_ID else site_id)
    except Exception:
        return "no trained model"
    return f"v{m.get('model_version', '?')}, trained {str(m.get('trained_at', ''))[:10]}"


# --------------------------------------------------------------------------- limitations (the /limitations list)
@st.cache_data(show_spinner=False)
def limitations() -> list[dict]:
    """The canonical list: the same function the API's GET /limitations serves."""
    from api.routes.system import limitations as served
    return served()["limitations"]


def headline_limits() -> list[str]:
    by = {x["id"]: x for x in limitations()}
    dom = by.get("irradiance_domain", {})
    out = [f"predictions only at ≥ {fmt.num(dom.get('min_w_m2'), 'irradiance')} W/m²" if dom else ""]
    out += ["one validated site", "day-ahead unvalidated"]
    c = by.get("corpus_publication_horizon", {})
    if c.get("newest_source_year"):
        out.append(f"documents up to {c['newest_source_year']}")
    return [x for x in out if x]


# --------------------------------------------------------------------------- knowledge base
@st.cache_data(show_spinner=False)
def _kb_documents(mtime_sources: float, mtime_chunks: float) -> pd.DataFrame:
    rows = list(csv.DictReader((KB / "sources.csv").open(encoding="utf-8-sig")))
    chunks = pd.read_parquet(CFG.KB_INDEX_META.parent / "kb_chunks.parquet", columns=["doc_id"])["doc_id"]
    n = chunks.value_counts()
    return pd.DataFrame([{"family": FAMILY.get(r["family"], r["family"]), "title": r["title"],
                          "publisher": r["publisher"], "year": int(r["year"]) if r["year"].isdigit() else None,
                          "tier": int(r["tier"]) if r["tier"].isdigit() else None,
                          "chunks": int(n.get(Path(r["filename"]).stem, 0))} for r in rows])


def kb_documents() -> pd.DataFrame:
    return _kb_documents(_mtime(KB / "sources.csv"), _mtime(CFG.KB_INDEX_META.parent / "kb_chunks.parquet"))


# --------------------------------------------------------------------------- shared resources (loaded once)
@st.cache_resource(show_spinner="Loading the retrieval index and reranker (once per server)")
def retrieval_ready() -> bool:
    from src.rag.rerank import cross_encoder
    from src.rag.retrieve import default_retriever
    default_retriever()
    cross_encoder()
    return True


# --------------------------------------------------------------------------- run log (no per-system figures)
def _family(run_id: Optional[str]) -> str:
    if not run_id:
        return "untagged (scripts, checks)"
    for k in ("phase7_test", "phase7_dev", "phase6", "phase5", "phase4", "demo", "api"):
        if run_id.startswith(k):
            return {"phase7_test": "Phase 7 test run", "phase7_dev": "Phase 7 dev ablations"}.get(k, k)
    return run_id.split("_")[0]


@st.cache_data(show_spinner=False)
def _call_log(mtime: float) -> pd.DataFrame:
    rows = []
    if mtime:
        for line in CFG.LLM_CALL_LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.append({"day": r["ts"][:10], "run": _family(r.get("run_id")), "api_attempts": int(r.get("api_attempts")
                         or 0) if not r.get("cached") else 0, "cache_hits": int(bool(r.get("cached"))),
                         "errors": int(bool(r.get("error")))})
    return pd.DataFrame(rows)


def call_log_by_run() -> pd.DataFrame:
    """API attempts and cache hits per run FAMILY and UTC day. Never per evaluated system (that is a result)."""
    df = _call_log(_mtime(CFG.LLM_CALL_LOG))
    if df.empty:
        return df
    return (df.groupby(["day", "run"], as_index=False).sum(numeric_only=True)
            .sort_values(["day", "run"], ascending=[False, True]))


def budget_by_day() -> pd.DataFrame:
    b = read_json(CFG.LLM_BUDGET_FILE) or {}
    return pd.DataFrame([{"quota day (Pacific)": d, "API attempts": n, "limit": CFG.LLM_DAILY_CALL_LIMIT}
                         for d, per in sorted(b.items(), reverse=True) if not d.startswith("_")
                         for _, n in per.items()])


def traces_summary() -> pd.DataFrame:
    """Which evaluation runs exist on disk: split, configuration, how many traces, written when. No outcomes."""
    root = EVALUATION / "traces"
    rows = []
    for split in sorted(p for p in root.glob("*") if p.is_dir()):
        for cfg in sorted(p for p in split.glob("*") if p.is_dir()):
            files = list(cfg.glob("*.json"))
            if files:
                times = [f.stat().st_mtime for f in files]
                rows.append({"split": split.name, "configuration": cfg.name.replace("_", " "), "traces": len(files),
                             "first written": fmt.stamp(min(times)), "last written": fmt.stamp(max(times))})
    return pd.DataFrame(rows)


def errors_summary() -> dict:
    root = EVALUATION / "errors"
    by = defaultdict(int)
    for f in root.rglob("*.json") if root.exists() else []:
        by[f.parent.name] += 1
    return dict(by)


def now() -> str:
    return fmt.stamp(datetime.now())
