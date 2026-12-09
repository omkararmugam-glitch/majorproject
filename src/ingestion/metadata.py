"""Metadata inferred from an upload, each item with its confidence, and the short list of questions to ask.

Read from the ingestion graph's own state (nothing here re-derives a number the graph already decided):

    timezone      in the data (aware timestamps) | confirmed by the repair ladder's solar-noon test at stated
                  coordinates | naive with no way to check (asked)
    resolution    the dominant sampling step and the share of steps at it: 1 / 5 / 10 / 15 / 30 / 60 min, or irregular
    units, scale  each mapped column's unit, certain (name or unambiguous values) or inferred (asked)
    energy        a cumulative meter or per-interval energy converted to power (stated)
    channels      several inverters / strings aggregated, or a stated total measured against its channels
    capacity      PROPOSED from the data (the capacity ladder, or the T0 power quantile); ALWAYS needs confirmation
    coordinates   read from the file, or absent: asked once; never defaulted to any site
    columns       per mapped column, the physics-verification score (src.ingestion.mapping_check) and whether it tied

A question is raised only for an item the system is NOT confident about (``ask``); everything else is shown with its
evidence and goes ahead. Answers are applied through the existing field editor (src.ingestion.identity.edit_fields),
which records them as ``edited`` with who and when.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from src.config import CFG
from src.schema import TIMESTAMP

HIGH, MEDIUM, LOW = "high", "medium", "low"
STANDARD_STEPS = (1, 5, 10, 15, 30, 60)


@dataclass
class Item:
    item: str
    value: object
    confidence: str                  # high | medium | low
    source: str                      # read | fitted | inferred | absent
    evidence: str
    ask: bool = False
    question: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MetadataRecord:
    items: list = field(default_factory=list)
    columns: list = field(default_factory=list)     # per mapped column: {canonical, column, score, tie, confident}

    @property
    def questions(self) -> list:
        return [i for i in self.items if i.ask] + [c for c in self.columns if not c["confident"]]

    def to_dict(self) -> dict:
        return {"items": [i.to_dict() for i in self.items], "columns": self.columns,
                "questions": [q.to_dict() if isinstance(q, Item) else q for q in self.questions]}

    def get(self, name: str) -> Optional[Item]:
        return next((i for i in self.items if i.item == name), None)


def resolution(t) -> dict:
    """{"minutes", "share", "kind": "<n> min" | "irregular", "standard": bool}."""
    d = (pd.Series(pd.to_datetime(t)).sort_values().diff().dt.total_seconds() / 60).dropna()
    d = d[d > 0]
    if d.empty:
        return {"minutes": None, "share": 0.0, "kind": "unknown (fewer than two distinct timestamps)",
                "standard": False}
    # logger jitter (5.00 / 5.02 / 5.03 min) is one interval: steps within RESOLUTION_JITTER of the mode count as it.
    # The mode is read on a grid fine enough for the step: 0.1 min for minute-scale steps, 1 s below a minute (a 5-s
    # step rounded to 0.1 min would be 6 s, and no step would then lie near the mode)
    sub_minute = float(d.median()) < 1.0
    vc = ((d * 60).round() / 60 if sub_minute else d.round(1)).value_counts()
    mode = float(vc.index[0])
    tol = max(CFG.RESOLUTION_JITTER * mode, 1 / 60)
    near = (d - mode).abs() <= tol
    if not near.any():                        # never NaN: the mode itself is a step size the file shows
        near = (d - mode).abs() <= (d - mode).abs().min()
    dom = float(d[near].median())
    if dom >= 1.0:
        dom = float(round(dom)) if abs(dom - round(dom)) <= tol else round(dom, 3)
    else:
        dom = round(dom * 60) / 60            # a whole number of seconds
    share = float(near.mean())
    regular = share >= CFG.RESOLUTION_REGULAR_SHARE
    label = f"{dom * 60:g} s" if dom < 1.0 else f"{dom:g} min"
    kind = label if regular else f"irregular (most common {label}, {share:.0%} of steps)"
    return {"minutes": dom, "share": share, "kind": kind, "standard": regular and round(dom) in STANDARD_STEPS
            and abs(dom - round(dom)) < 1e-6}


def infer(state: dict, choice_summary: Optional[dict] = None) -> MetadataRecord:
    """The metadata record of one ingestion (``src.ingestion.graph`` final state)."""
    rec = MetadataRecord()
    m = state.get("mapping")
    raw = state.get("raw")
    can = state.get("canonical")
    intake = state.get("intake")
    ladders = state.get("ladders") or {}
    choices = (m.choices if m is not None else {}) or {}

    # ---- timezone
    tcol = m.source(TIMESTAMP) if m is not None else None
    aware = False
    if raw is not None and tcol in getattr(raw, "columns", []):
        s = raw[tcol]
        aware = bool(getattr(getattr(s, "dt", None), "tz", None)) if pd.api.types.is_datetime64_any_dtype(s) else \
            bool(s.dropna().astype(str).head(200).str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True).mean() > 0.9)
    off = getattr(intake, "clock_offset_hours", None) if intake is not None else None
    loc = ladders.get("location")
    if aware:
        rec.items.append(Item("timezone", "in the data", HIGH, "read", "timestamps carry their UTC offset"))
    elif off is not None:
        rec.items.append(Item("timezone", f"UTC{off:+g} h", HIGH, "inferred",
                              "naive clock; its UTC offset confirmed by the repair ladder's solar-noon test at the "
                              "coordinates stated in the file"))
    else:
        clock_lon = (loc.value or {}).get("longitude") if loc is not None and getattr(loc, "value", None) else None
        rec.items.append(Item("timezone", "naive: read as site local standard time", LOW, "absent",
                              "the timestamps carry no offset and no stated coordinates let the solar-noon test check "
                              "it" + (f" (the irradiance envelope implies a clock longitude of {clock_lon:.1f}°, a "
                                      "property of the clock, not a place)" if clock_lon is not None else ""),
                              ask=True, question="Which UTC offset (or time zone) do the timestamps use?"))

    # ---- resolution
    if can is not None and TIMESTAMP in can:
        r = resolution(can[TIMESTAMP])
        conf = HIGH if r["standard"] else MEDIUM if r["minutes"] and r["share"] >= CFG.RESOLUTION_REGULAR_SHARE else LOW
        rs = state.get("resampled")
        if rs:                                 # the native step is the file's; the record was averaged afterwards
            r = resolution(pd.to_datetime(state["fixed"][m.source(TIMESTAMP)], errors="coerce").dropna())                 if state.get("fixed") is not None and m is not None else r
            conf = HIGH if r["standard"] else MEDIUM if r["minutes"] and r["share"] >= CFG.RESOLUTION_REGULAR_SHARE                 else LOW
        rec.items.append(Item("resolution", r["kind"], conf, "inferred",
                              (f"{r['share']:.0%} of steps at the dominant interval" if r["minutes"] else r["kind"])
                              + (f"; {rs['why']}" if rs else "")))

    # ---- units and scale, per mapped column
    if m is not None:
        for canon, col in m.columns.items():
            if canon == TIMESTAMP:
                continue
            conv = next((c for c in m.conversions if c.get("canonical") == canon), None)
            unit = m.units.get(canon)
            certain = True if conv is None else bool(conv.get("certain", True))
            rec.items.append(Item(f"unit: {canon}", unit, HIGH if certain else MEDIUM, "inferred",
                                  (conv or {}).get("reason") or f"'{col}' read as {unit}",
                                  ask=not certain, question=(f"Is '{col}' in {unit}?" if not certain else "")))
    # ---- energy columns converted
    for d in (getattr(state.get("intake_raw"), "defects", None) or []):
        if getattr(d, "defect", "") == "Energy column converted to power":
            rec.items.append(Item("energy", d.detail, HIGH, "read", d.detail))

    # ---- channels
    for g in ((choice_summary or {}).get("channels") or {}).get("groups", []):
        conf = HIGH if g["action"] in ("summed", "total kept") else LOW
        rec.items.append(Item("channels: " + g["quantity"], g.get("new_column") or g.get("total"), conf, "inferred",
                              g["detail"], ask=g["action"] == "total kept (disagrees)",
                              question=("The plant total disagrees with the sum of its channels: which is the plant's "
                                        "power?") if g["action"] == "total kept (disagrees)" else ""))

    # ---- capacity: always a proposal
    cap = ladders.get("capacity")
    capv = getattr(cap, "value", None) if cap is not None else (state.get("capacity_proposal") or {}).get("value")
    method = (getattr(cap, "method", "") or getattr(cap, "rung", "")) if cap is not None else \
        (state.get("capacity_proposal") or {}).get("method", "")
    capci = getattr(cap, "ci", None) if cap is not None else (state.get("capacity_proposal") or {}).get("ci")
    rng = (f" (range {capci[0]:,.0f} to {capci[1]:,.0f} W)" if capci and None not in capci else
           " (no range: too few days to resample)")
    rec.items.append(Item("capacity", None if capv is None else round(float(capv), 1), MEDIUM if capv else LOW,
                          "fitted" if capv else "absent", f"proposed from the data: {method}{rng}" if capv else
                          "the data could not propose one", ask=True,
                          question="Confirm the plant's rated capacity (W)." if capv else
                          "What is the plant's rated capacity (W)?"))

    # ---- coordinates
    lv = getattr(loc, "value", None) if loc is not None else None
    read = bool(lv) and getattr(loc, "level", 9) == 1
    t0day = state.get("power_only_daylight") or {}
    if loc is None and t0day.get("level") == 1:        # T0: coordinates the file states (the daylight rung read them)
        lv, read = t0day.get("value"), True
    if read:
        rec.items.append(Item("coordinates", {"latitude": lv.get("latitude"), "longitude": lv.get("longitude")}, HIGH,
                              "read", "stated in the file"))
    else:
        rec.items.append(Item("coordinates", None, LOW, "absent",
                              "not stated in the file; a location fitted from the irradiance envelope is a clock "
                              "longitude, never used to ask a weather service" if lv else "not stated in the file",
                              ask=True, question="Where is the plant (latitude, longitude)? Needed for forecast "
                                                 "weather (T3); nothing is assumed meanwhile."))

    # ---- per-column confidence
    for canon, d in choices.items():
        if canon.startswith("_") or not isinstance(d, dict) or not d.get("chosen"):
            continue
        sc = next((s["score"] for s in d.get("scores") or [] if s.get("column") == d["chosen"]), None)
        tie = bool(d.get("tie"))
        confident = (not tie) and sc is not None and sc >= CFG.MAPPING_CONFIDENT_SCORE
        rec.columns.append({"canonical": canon, "column": d["chosen"], "score": sc, "tie": tie,
                            "source": d.get("source"), "confident": confident,
                            "question": "" if confident else (f"Is '{d['chosen']}' the {canon.replace('_', ' ')} "
                                                              f"column? (physics score {sc if sc is None else round(sc, 2)}"
                                                              f"{', tied' if tie else ''})")})
    return rec
