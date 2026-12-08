"""Typed evidence — the project's central abstraction (Part B).

Every piece of evidence carries a provenance type, and each type has its own verification rule:

    DOC   retrieved passage        -> verified by local NLI entailment (numbers: exact match in the passage)
    DATA  computed from dataset    -> verified by re-executing the recorded query
    MODEL prediction / attribution -> deterministic, from PredictionResult (exact match)
    TOOL  calculator / weather     -> the tool's return value (exact match)

Every sentence the system emits must trace to at least one ``Evidence`` or it is removed.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class EvidenceType(str, Enum):
    DOC = "doc"
    DATA = "data"
    MODEL = "model"
    TOOL = "tool"


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    type: EvidenceType
    content: str                                  # human-readable statement
    source_ref: str                               # doc title + page | dataset query | model name | tool name
    tier: Optional[int] = None                    # source quality, DOC only (1 best)
    retrieval_score: Optional[float] = None       # reranker probability, DOC only
    raw: dict = field(default_factory=dict)       # structured payload
    site_id: Optional[str] = None                 # DATA / MODEL / TOOL: the site it belongs to; DOC: None (shared corpus)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    def numbers(self) -> list[str]:
        """Every number written in this evidence (content + numeric payload), as strings."""
        vals = list(NUMBER_RE.findall(self.content))
        for v in _walk_numbers(self.raw):
            vals.append(v)
        return vals


NUMBER_RE = re.compile(r"(?<![A-Za-z])[-−–]?\d+(?:[.,]\d+)?")


def _walk_numbers(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        out.append(repr(obj))
    elif isinstance(obj, str):
        out.extend(NUMBER_RE.findall(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.startswith("_"):     # verifier metadata (e.g. "_interval"), not a stated number
                continue
            out.extend(_walk_numbers(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_walk_numbers(v))
    return out


# --------------------------------------------------------------------------- converters
def from_chunk(hit: dict, idx: int) -> Evidence:
    """A retrieved, reranked chunk (``rag.rerank.search`` record) -> DOC evidence."""
    pages = f"p. {hit['page_start']}" + (f"-{hit['page_end']}" if hit["page_end"] != hit["page_start"] else "")
    return Evidence(evidence_id=f"D{idx}", type=EvidenceType.DOC, content=hit["text"],
                    source_ref=f"{hit['title']} ({hit['publisher']}, {hit['year']}), {pages}"
                               + (f", §{hit['section_heading']}" if hit.get("section_heading") else ""),
                    tier=int(hit["tier"]),
                    retrieval_score=None if hit["scores"].get("rerank_prob") is None else float(hit["scores"]["rerank_prob"]),
                    raw={"chunk_id": hit["chunk_id"], "doc_id": hit["doc_id"], "page_start": int(hit["page_start"]),
                         "page_end": int(hit["page_end"]), "section_heading": hit.get("section_heading", ""),
                         "scores": hit["scores"], "ranks": hit["ranks"]})


def from_prediction(r, idx: int, call: dict, attribution: Optional[dict] = None) -> Evidence:
    """A Part A ``PredictionResult`` -> MODEL evidence (numbers exactly as returned).

    The statement names the INPUTS the prediction was made for: without them the LLM cannot link
    "162.0 W" to the question's "800 W/m²" (observed: it declared the prediction missing).
    ``attribution`` (src.attribution.shapley_conditional) is appended as one sentence when given (Phase 6)."""
    import math

    def _fmt(v, unit):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:g} {unit}"
    parts = [p for p in (_fmt(r.inputs.gt, "W/m² irradiance"), _fmt(r.inputs.temp_mid_avg, "°C module temperature"),
                         _fmt(r.inputs.tamb, "°C air temperature"), _fmt(r.inputs.ws, "m/s wind")) if p]
    cond = "For " + ", ".join(parts) if parts else "For the given inputs"
    if r.inputs.timestamp is not None:
        cond += f" at {r.inputs.timestamp}"
    if r.horizon_minutes and r.mode.value == "forecast":
        cond += f" (forecast {r.horizon_minutes} min ahead of that origin)"
    cond += ": "
    if r.predicted_pmax is None:
        stmt = (f"The model returned NO prediction (in_domain={r.in_domain}; reasons: "
                f"{', '.join(x.value for x in r.ood_reasons)}).")
    else:
        stmt = f"Model {_display(r.model_name)} predicts {r.predicted_pmax:.1f} W"
        if r.prediction_interval:
            stmt += f" (90% interval {r.prediction_interval[0]:.1f}-{r.prediction_interval[1]:.1f} W)"
        if r.expected_mae is not None:
            stmt += f"; expected error (MAE) {r.expected_mae:.1f} W"
        stmt += f"; in_domain={r.in_domain}"
        if not r.in_domain:
            stmt += f" ({', '.join(x.value for x in r.ood_reasons)}; error estimate extrapolated)"
        if r.observed_pmax is not None:
            stmt += f"; measured value {r.observed_pmax:.1f} W"
        stmt += "."
    raw = {"call": call, "predicted_pmax": None if r.predicted_pmax is None else round(float(r.predicted_pmax), 1),
           "prediction_interval": None if not r.prediction_interval else [round(float(x), 1) for x in r.prediction_interval],
           "expected_mae": None if r.expected_mae is None else round(float(r.expected_mae), 1),
           "in_domain": r.in_domain, "ood_reasons": [x.value for x in r.ood_reasons],
           "expected_mae_extrapolated": r.expected_mae_extrapolated, "observed_pmax": r.observed_pmax,
           "inputs": {"irradiance": r.inputs.gt, "module_temp": r.inputs.temp_mid_avg, "ambient_temp": r.inputs.tamb,
                      "wind_speed": r.inputs.ws, "timestamp": str(r.inputs.timestamp) if r.inputs.timestamp else None},
           "notes": list(r.notes), "used_fallback": r.used_fallback, "fallback_reason": getattr(r, "fallback_reason", None),
           "_cleaning": getattr(r, "cleaning", None), "_target": getattr(r, "target", None), "mode": r.mode.value,
           "horizon_minutes": r.horizon_minutes}
    if attribution is not None:
        from src.attribution import describe
        stmt += " " + describe(attribution)
        raw["attribution"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in attribution.items()
                              if k != "attributions"} | {"attributions": {k: round(v, 1) for k, v in
                                                                          attribution["attributions"].items()}}
    from src.site_data import split_model_name
    site = split_model_name(r.model_name)[1]
    raw["site_id"] = site
    return Evidence(evidence_id=f"M{idx}", type=EvidenceType.MODEL, content=cond + stmt,
                    source_ref=f"{_display(r.model_name)} v{r.model_version} ({r.mode.value})", raw=raw, site_id=site)


def _display(model_name: str) -> str:
    """The model as evidence names it: base name plus the site's own label suffix (src.site_data.labels)."""
    from src.site_data import labels, split_model_name
    base, site = split_model_name(model_name)
    return base + labels(site)["model_suffix"] if site else base


def from_data(result: dict, idx: int) -> Evidence:
    """A bounded DATA_QUERY result (``src.data_query.run``) -> DATA evidence, carrying the query for re-execution."""
    from src.site_data import labels
    site = result.get("site_id")
    return Evidence(evidence_id=f"Q{idx}", type=EvidenceType.DATA, content=result["statement"],
                    source_ref=f"data_query:{result['query']['op']} on {labels(site)['dataset']}", raw=result,
                    site_id=site)


# --------------------------------------------------------------------------- the model's quality record (src.quality)
def quality_evidence(model_name: str, idx: int = 1) -> Optional[Evidence]:
    """The quality record stored with the model that made a prediction, as DATA evidence: what it was trained on, what
    was excluded and why, the repairs, the absent features, the validity domain's coverage and the regimes without a
    valid interval. None for a model trained before quality records existed (its sidecar has none)."""
    from src.site_data import split_model_name
    base, site = split_model_name(str(model_name))
    if not site:
        return None
    try:
        from src.predict import _model
        rec = _model(base, site)[1].get("quality")
    except Exception:  # noqa: BLE001
        return None
    if not rec:
        return None
    from src.quality import domain_line, headline
    q = rec["rows_quarantined"]
    why = "; ".join(f"{k}: {v:,}" for k, v in sorted(q["by_reason"].items(), key=lambda kv: -kv[1]))
    text = (f"Model {_display(model_name)} was {headline(rec)}. Expected error {rec['expected_error']['mae_w']:.2f} W, "
            f"measured on {rec['expected_error']['measured_on']}."
            + (f" Excluded: {why}." if why else "") + (" " + (domain_line(rec) or "")))
    return Evidence(evidence_id=f"S{idx}", type=EvidenceType.DATA, content=text.strip(),
                    source_ref=f"quality record of {_display(model_name)} (model sidecar, rule {rec['rule_version']})",
                    raw={k: v for k, v in rec.items()}, site_id=site)


# --------------------------------------------------------------------------- repairs (src.cleaning.repair)
REPAIR_FIELDS = ("id", "defect", "column", "outcome", "rows", "repair", "test", "unit", "before", "after", "threshold",
                 "margin", "threshold_from", "reference", "days")


def from_repair(record: dict, idx: int, site_id: Optional[str] = None) -> Evidence:
    """A repair-ladder record (``decision_trace.json`` -> ``repairs``) as DATA evidence: the defect, the repair, the
    test, the measured result before and after it, the threshold derived from the column and the margin. A number
    that went through a repair traces back to it here."""
    return Evidence(evidence_id=f"R{idx}", type=EvidenceType.DATA, content=record.get("detail") or record["defect"],
                    source_ref=f"repair ladder: {record['id']} (decision_trace.json)",
                    raw={k: record.get(k) for k in REPAIR_FIELDS}, site_id=site_id)


def verify_repair(e: Evidence) -> bool:
    """Re-check the recorded arithmetic: a repair stands only if its measured result is inside its threshold, and,
    where a 'before' was measured, the values sat outside it before the repair. Quarantined and refused records
    must NOT pass their own test (or have none)."""
    r = e.raw
    after, thr, before = r.get("after"), r.get("threshold"), r.get("before")
    if r.get("outcome") == "repaired":
        if r.get("unit") == "r":                     # a correlation: higher is the pass direction
            return after is not None and thr is not None and after > thr
        if thr is None:                              # a physics band (performance ratio): recorded in threshold_from
            return after is not None
        return after is not None and after <= thr and (before is None or before > thr)
    if r.get("outcome") in ("quarantined", "refused"):
        return after is None or thr is None or (after > thr if r.get("unit") != "r" else after <= thr)
    return True


def repair_evidence(site_id: str) -> list[Evidence]:
    """Every repair-ladder outcome that changed or removed rows for a registered site, as DATA evidence."""
    import json

    from src.registry import site_dir
    p = site_dir(site_id) / "decision_trace.json"
    if not p.exists():
        return []
    recs = json.loads(p.read_text(encoding="utf-8")).get("repairs") or []
    keep = [r for r in recs if r.get("outcome") in ("repaired", "quarantined", "refused", "reverted")]
    return [from_repair(r, i + 1, site_id) for i, r in enumerate(keep)]
