"""Exports that keep their provenance: every file starts with site, model version, rule version, corpus version, mode,
window and when it was computed. A CSV exports the ROWS behind a view, never a rendered figure; a PDF carries a
summary and its claim ledger.
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from typing import Optional

import pandas as pd


def provenance(site_id: str, mode: str, start, end) -> dict:
    from src.context import corpus_version
    from src.registry import site_dir
    d = site_dir(site_id)
    side = d / "conditional_env_time.json"
    fit = d / "fitted_parameters.json"
    model_v = json.loads(side.read_text(encoding="utf-8")).get("model_version") if side.exists() else None
    rule_v = ((json.loads(fit.read_text(encoding="utf-8"))["parameters"].get("cleaning_limits") or {}).get("value")
              or {}).get("rule_version") if fit.exists() else None
    return {"site": site_id, "model_version": model_v or "none", "rule_version": rule_v or "none",
            "corpus_version": corpus_version() or "none", "mode": mode, "window": f"{start} to {end}",
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def csv_bytes(rows: pd.DataFrame, prov: dict) -> bytes:
    """``# key: value`` header lines, then the rows (with their own model_version column when they have one)."""
    head = "".join(f"# {k}: {v}\n" for k, v in prov.items())
    return (head + rows.to_csv(index=False)).encode("utf-8")


def summary_pdf(summary: dict, prov: dict) -> bytes:
    """A summary and its claim ledger, as text pages (matplotlib PdfPages; no extra dependency)."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    a = summary.get("answer", {})
    lines = ["PROVENANCE"] + [f"  {k}: {v}" for k, v in prov.items()] + ["", "SUMMARY"]
    for s in a.get("final_sentences", []) or [{"text": a.get("abstain_reason") or "no verified sentence",
                                              "evidence_ids": []}]:
        lines += textwrap.wrap(f"- {s['text']} [{', '.join(s.get('evidence_ids', []))}]", 100)
    lines += ["", "CLAIM LEDGER"]
    for att in a.get("attempts", []):
        for v in att.get("verdicts", []):
            lines += textwrap.wrap(f"- {v['verdict']} ({v['type']}, {v.get('evidence_id')}): {v['claim']}", 100)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for i in range(0, max(len(lines), 1), 55):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.06, 0.96, "\n".join(lines[i:i + 55]), va="top", family="monospace", fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()


def view_rows(site_id: str, mode: str, granularity: str, alpha: float, start=None, end=None) -> pd.DataFrame:
    """The rows behind an archive view at a granularity (the same aggregate the view renders)."""
    from app.components import aggregates as AG
    rows = AG.aggregate(site_id, mode, granularity, alpha)["rows"]
    key = "local" if granularity == "hour" else "period"
    if len(rows) and start is not None:
        rows = rows[(rows[key] >= pd.Timestamp(start)) & (rows[key] <= pd.Timestamp(end))]
    return rows
