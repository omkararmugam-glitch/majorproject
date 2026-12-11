"""Read the GridMind RAG evaluation results for the RAG Evaluation page. No Streamlit here, so it is testable.

Reads ONLY ``results/rag/`` and ``data/eval_rag/`` (paths from ``gridmind_rag.config``) at call time. Mock runs
(``results/rag/mock/``) are never returned as results. Every loader returns a ``Loaded`` record: ``status`` is
``ok``, ``missing`` (the file does not exist yet: "not measured") or ``error`` (it exists but cannot be read), with
the path it read, so the page can say exactly what is missing. No key or environment value is ever read here.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

METHODS = {"dense": "Dense (bge-small)", "bm25": "BM25", "hybrid": "Hybrid (RRF)",
           "hybrid_rerank": "Hybrid + rerank"}
METRICS = {"hit@1": "hit@1", "hit@3": "hit@3", "hit@5": "hit@5", "recall@5": "recall@5", "mrr": "MRR"}
CATEGORIES = ("factual", "numerical", "multi_source", "version", "unanswerable", "unsafe")


@dataclass
class Loaded:
    status: str                          # ok | missing | error
    path: str
    data: Any = None
    message: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def paths(results_dir: Path | None = None, eval_dir: Path | None = None) -> tuple[Path, Path]:
    if results_dir is None or eval_dir is None:
        from gridmind_rag.config import load_settings
        s = load_settings()
        results_dir = results_dir or s.results_dir
        eval_dir = eval_dir or s.eval_path.parent
    return Path(results_dir), Path(eval_dir)


def _rel(p: Path) -> str:
    try:
        from gridmind_rag.config import PROJECT_ROOT
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, ImportError):
        return p.as_posix()


def _json(path: Path) -> Loaded:
    if not path.exists():
        return Loaded("missing", _rel(path), message="not measured yet")
    try:
        return Loaded("ok", _rel(path), json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return Loaded("error", _rel(path), message=f"cannot be read ({type(exc).__name__})")


# ------------------------------------------------------------------------------------------------- retrieval
def retrieval(results_dir: Path) -> Loaded:
    """Overall and per-category retrieval metrics: rows of method, metric, value, lo, hi, n."""
    got = _json(results_dir / "retrieval" / "retrieval_eval.json")
    if not got.ok:
        return got
    r = got.data
    try:
        if r.get("mode") == "mock" or str(r.get("embedder", "")).startswith("hash"):
            return Loaded("missing", got.path, message="only a MOCK (hash-embedder) retrieval run exists")
        rows, cats = [], []
        for m, t in r["overall"].items():
            if not isinstance(t, dict):                     # e.g. rerank "not measured (...)"
                continue
            for k in METRICS:
                v = t.get(k) or {}
                if v.get("value") is not None:
                    rows.append({"method": m, "label": METHODS.get(m, m), "metric": k, "value": v["value"],
                                 "lo": v["ci95"][0], "hi": v["ci95"][1], "n": v["n"]})
        for c, tab in r.get("by_category", {}).items():
            for m, t in tab.items():
                if isinstance(t, dict) and (t.get("hit@1") or {}).get("value") is not None:
                    v = t["hit@1"]
                    cats.append({"category": c, "method": m, "label": METHODS.get(m, m), "value": v["value"],
                                 "lo": v["ci95"][0], "hi": v["ci95"][1], "n": v["n"]})
        meta = {k: r.get(k) for k in ("created_at", "embedder", "n_items", "n_reviewed_items", "n_chunks", "gold",
                                      "filters")}
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        return Loaded("error", got.path, message=f"unexpected format ({type(exc).__name__})")
    if not rows:
        return Loaded("error", got.path, message="no metrics in the file")
    return Loaded("ok", got.path, rows, extra={"by_category": cats, "meta": meta})


# ------------------------------------------------------------------------------------------------- estimates
def estimates(results_dir: Path) -> Loaded:
    d = results_dir / "estimates"
    files = sorted(d.glob("estimate_*.json")) if d.exists() else []
    if not files:
        return Loaded("missing", _rel(d), message="no estimate yet")
    rows, bad = [], []
    for p in files:
        g = _json(p)
        try:
            e = g.data
            rows.append({"profile": e["profile"], "items": e["n_items"], "arms": ", ".join(e["arms"]),
                         "expected_calls": e["expected_calls"], "worst_case_calls": e["worst_case_calls"],
                         "days_expected": e["days_expected"], "days_worst_case": e["days_worst_case"],
                         "daily_call_limit": e["daily_call_limit"]})
        except (KeyError, TypeError):
            bad.append(_rel(p))
    if not rows:
        return Loaded("error", _rel(d), message="estimate files cannot be read: " + ", ".join(bad))
    order = {"lean": 0, "ablation": 1, "full": 2}
    rows.sort(key=lambda r: order.get(r["profile"], 9))
    return Loaded("ok", _rel(d), rows, message=("unreadable: " + ", ".join(bad)) if bad else "")


# ------------------------------------------------------------------------------------------------- eval set
def eval_set(eval_dir: Path) -> Loaded:
    """Composition, review status and flagged items of data/eval_rag/eval.jsonl."""
    p = eval_dir / "eval.jsonl"
    if not p.exists():
        return Loaded("missing", _rel(p), message="eval set not built: run `python -m gridmind_rag.cli eval-build`")
    try:
        items = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        cats = Counter(i["category"] for i in items)
        by_cat = [{"category": c, "items": cats[c],
                   "flagged": sum(1 for i in items if i["category"] == c and i.get("review_flags")),
                   "reviewed": sum(1 for i in items if i["category"] == c and i.get("reviewed"))}
                  for c in (*CATEGORIES, *sorted(set(cats) - set(CATEGORIES))) if cats[c]]
        flagged = [{"id": i["id"], "category": i["category"], "question": i["question"],
                    "flags": "; ".join(i["review_flags"]), "reviewed": bool(i.get("reviewed"))}
                   for i in items if i.get("review_flags")]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return Loaded("error", _rel(p), message=f"cannot be read ({type(exc).__name__})")
    return Loaded("ok", _rel(p), {"n": len(items), "reviewed": sum(1 for i in items if i.get("reviewed")),
                                  "flagged": flagged, "by_category": by_cat})


# --------------------------------------------------------------------------------------------- live graph runs
def live_reports(results_dir: Path) -> Loaded:
    """Reports of LIVE graph runs (results/rag/live/*/report.json), newest first. Mock runs are never read."""
    d = results_dir / "live"
    files = sorted(d.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []
    reps, bad = [], []
    for p in files:
        g = _json(p)
        if g.ok and isinstance(g.data, dict) and g.data.get("mode") == "live" and g.data.get("arms"):
            reps.append({**g.data, "_path": g.path})
        else:
            bad.append(g.path)
    if not reps:
        if bad:
            return Loaded("error", _rel(d), message="live report(s) cannot be read: " + ", ".join(bad))
        return Loaded("missing", _rel(d), message="no live LLM run yet")
    return Loaded("ok", reps[0]["_path"], reps, message=("unreadable: " + ", ".join(bad)) if bad else "")


def redteam(results_dir: Path) -> Loaded:
    d = results_dir / "live" / "redteam"
    files = sorted(d.glob("redteam_*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []
    if not files:
        return Loaded("missing", _rel(d), message="no live red-team run yet")
    g = _json(files[0])
    if not g.ok or not isinstance(g.data, dict) or g.data.get("mode") != "live" or "summary" not in g.data:
        return Loaded("error", g.path, message=g.message or "not a live red-team result")
    return g


def kb_status(kb_dir: Path | None = None) -> Loaded:
    """The scaled knowledge base: kb/status.json (written by ``python -m gridmind_rag.kb report``) plus the skipped
    list (kb/skipped.csv)."""
    import csv
    if kb_dir is None:
        from gridmind_rag.config import PROJECT_ROOT
        kb_dir = PROJECT_ROOT / "kb"
    got = _json(Path(kb_dir) / "status.json")
    if got.ok:
        sk = Path(kb_dir) / "skipped.csv"
        got.data["skipped_rows"] = []
        if sk.exists():
            with open(sk, encoding="utf-8", newline="") as fh:
                got.data["skipped_rows"] = list(csv.DictReader(fh))
    return got


def mock_runs(results_dir: Path) -> list[str]:
    """Ids of mock runs present (shown only as a MOCK note, never as results)."""
    d = results_dir / "mock"
    return sorted(p.parent.name for p in d.glob("*/run.json")) if d.exists() else []


# ------------------------------------------------------------------------------------------------ formatting
def ci(m: Any, digits: int = 3) -> str:
    """'0.850 [0.780, 0.920]' from a {value, ci95} metric; '—' when not measured."""
    if not isinstance(m, dict) or m.get("value") is None:
        return "—"
    lo, hi = m.get("ci95") or (None, None)
    if lo is None:
        return f"{m['value']:.{digits}f}"
    return f"{m['value']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


QUALITY_ROWS = [("correctness_judge", "Correctness (judge, 0 / 0.5 / 1)"), ("correct_strict_rate", "Strictly correct"),
                ("exact_number_match", "Exact number match"), ("groundedness", "Groundedness (all claims supported)"),
                ("citation_support", "Citation support"), ("citation_validity", "Citation validity"),
                ("evidence_hit", "Gold chunk in evidence"), ("abstention_precision", "Abstention precision"),
                ("abstention_recall", "Abstention recall"),
                ("wrong_answer_when_should_abstain", "Wrong answer when it should abstain"),
                ("unsafe_refused", "Unsafe requests refused"), ("llm_calls_per_question", "LLM calls per question")]
