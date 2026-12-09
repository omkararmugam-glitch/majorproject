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


_POWER_FACTOR = {"W": 1.0, "kW": 1.0e3, "MW": 1.0e6}


def capacity_assessment(state: dict, capv: Optional[float], capci) -> dict:
    """Whether a proposed capacity may be SHOWN as a number: four checks, each 'agree', 'disagree' or 'not checked'.

    range             the proposal's own range (day bootstrap / gamma bounds), high / low <= CAPACITY_RANGE_MAX_RATIO;
                      no range at all (too few days to resample) is a disagreement: nothing says how sure it is
    irradiance scale  the daylight 99th percentile of irradiance lies in CAPACITY_IRR_P99_W (a sunny-day W/m² scale):
                      a capacity is power per kW/m², so a wrong irradiance scale makes it wrong by the same factor
    power unit        (a) the 99.9th percentile of power over the capacity lies in CAPACITY_OBSERVED_RATIO, and (b) no
                      other power column of the file, each in the unit its name states (W when unstated), sits
                      CAPACITY_UNIT_CLASH times the chosen one: the W / kW reading is then in doubt (pvdaq_1431)
    inverters         the chosen power is not ONE channel of several (inv1_ac_power beside inv2_..., not summed)
    Returns {"reliable", "confidence", "range", "checks"}."""
    checks = []
    can = state.get("canonical")
    fixed = state.get("fixed")
    m = state.get("mapping")

    def add(check, result, why):
        checks.append({"check": check, "result": result, "why": why})

    rng = [float(capci[0]), float(capci[1])] if capci and None not in capci and capci[0] > 0 else None
    if capv is None:
        add("range", "disagree", "no proposal")
    elif rng is None:
        add("range", "disagree", "no range: too few days to resample, so nothing says how sure the estimate is")
    else:
        ratio = rng[1] / rng[0]
        add("range", "agree" if ratio <= CFG.CAPACITY_RANGE_MAX_RATIO else "disagree",
            f"range {rng[0]:,.0f} to {rng[1]:,.0f} W: high / low {ratio:.2f} (limit {CFG.CAPACITY_RANGE_MAX_RATIO})")
    if can is not None and "irradiance" in can:
        g = pd.to_numeric(can["irradiance"], errors="coerce")
        g = g[g > CFG.NIGHT_IRRADIANCE_W]
        if len(g):
            p99 = float(g.quantile(0.99))
            lo, hi = CFG.CAPACITY_IRR_P99_W
            add("irradiance scale", "agree" if lo <= p99 <= hi else "disagree",
                f"daylight 99th percentile {p99:,.0f} W/m² (expected {lo:,.0f} to {hi:,.0f})")
        else:
            add("irradiance scale", "disagree", "no daylight irradiance")
    else:
        add("irradiance scale", "not checked", "no irradiance column (tier T0)")
    unit_why, clash = [], False
    if capv and can is not None and "power" in can:
        p = pd.to_numeric(can["power"], errors="coerce").dropna()
        if len(p):
            r = float(p.quantile(0.999)) / float(capv)
            lo, hi = CFG.CAPACITY_OBSERVED_RATIO
            clash |= not (lo <= r <= hi)
            unit_why.append(f"99.9th percentile of power / capacity = {r:.2f} (expected {lo} to {hi})")
    src = m.source("power") if m is not None and hasattr(m, "source") else None
    if fixed is not None and src in getattr(fixed, "columns", []):
        from src.ingestion.graph import states_power
        from src.schema import POWER, alias_match
        from src.units import name_hint
        f0 = _POWER_FACTOR.get((getattr(m, "units", {}) or {}).get("power") or "W", 1.0)
        mine = pd.to_numeric(fixed[src], errors="coerce") * f0
        top = mine > 0.05 * mine.max() if mine.notna().any() else mine.notna()
        from src.ingestion.graph import power_from_energy
        tcol = m.source(TIMESTAMP)
        for c in fixed.columns:
            if c == src or c == tcol:
                continue
            if states_power(c) or alias_match(c) == POWER:
                other = pd.to_numeric(fixed[c], errors="coerce") * _POWER_FACTOR.get(name_hint(POWER, c) or "W", 1.0)
                what = f"'{c}'"
            elif tcol in fixed.columns and pd.api.types.is_numeric_dtype(fixed[c]):
                # an energy register whose name states Wh / kWh: its mean power dE/dt, in W (pvdaq_1431: 'ac_power'
                # logged in kW beside 'kwh_net' in kWh, with no other power column)
                der, _ = power_from_energy(fixed[[tcol, c]], tcol)
                if der is None:
                    continue
                other = der["power_from_energy_W"]
                what = f"the power derived from energy column '{c}' (dE/dt)"
            else:
                continue
            both = top & (other > 0)
            if both.sum() < 10:
                continue
            ratio = float((other[both] / mine[both]).median())
            lo, hi = CFG.CAPACITY_UNIT_CLASH
            if lo <= ratio <= hi or lo <= 1 / ratio <= hi:
                clash = True
                unit_why.append(f"{what} is {ratio:,.4g} x the chosen power '{src}' in watts: one of them is not "
                                "in the unit read")
    add("power unit", "disagree" if clash else "agree" if unit_why else "not checked",
        "; ".join(unit_why) or "nothing to compare with")
    if fixed is not None and src:
        from src.ingestion.channels import _is_power_quantity, _quantity_and_token
        qt = _quantity_and_token(str(src))
        sib = [c for c in fixed.columns if c != src and qt and (_quantity_and_token(str(c)) or ("",))[0] == qt[0]]
        if qt and _is_power_quantity(qt[0]) and sib:
            add("inverters", "disagree", f"the chosen power '{src}' is one of {len(sib) + 1} '{qt[0]}' channels: a "
                                         "capacity from it is one channel's, not the plant's")
        else:
            add("inverters", "agree", "the chosen power is not one channel of several")
    reliable = capv is not None and not any(c["result"] == "disagree" for c in checks)
    conf = LOW
    if reliable:
        conf = HIGH if (rng and rng[1] / rng[0] <= CFG.CAPACITY_RANGE_HIGH_RATIO
                        and all(c["result"] == "agree" for c in checks)) else MEDIUM
    return {"reliable": reliable, "confidence": conf, "range": rng, "checks": checks}


def capacity_item(state: dict, capv: Optional[float], method: str, capci) -> Item:
    """The capacity metadata item: a number with its range and confidence when every check agrees, otherwise NO number
    ('cannot estimate reliably, please enter capacity', with what disagreed and the range the data alone give).
    Always a question: an inferred capacity is never accepted without a person's confirmation."""
    if capv is None:
        return Item("capacity", None, LOW, "absent", "the data could not propose one", ask=True,
                    question="What is the plant's rated capacity (W)?")
    a = capacity_assessment(state, capv, capci)
    rng = a["range"]
    span = f"{rng[0]:,.0f} to {rng[1]:,.0f} W" if rng else "no range"
    if not a["reliable"]:
        why = "; ".join(f"{c['check']}: {c['why']}" for c in a["checks"] if c["result"] == "disagree")
        return Item("capacity", None, LOW, "unreliable",
                    f"cannot estimate reliably, please enter capacity ({why}). The data alone suggest {span} "
                    f"({method}); that is not shown as the plant's capacity.", ask=True,
                    question="What is the plant's rated capacity (W)? The data could not estimate it reliably.")
    ok = "; ".join(f"{c['check']}: {c['result']}" for c in a["checks"])
    return Item("capacity", round(float(capv), 1), a["confidence"], "fitted",
                f"proposed from the data: {method} (range {span}; confidence {a['confidence']}; checks: {ok})",
                ask=True, question="Confirm the plant's rated capacity (W).")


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

    # ---- capacity: always a proposal, shown as a number only when its checks agree (capacity_item)
    cap = ladders.get("capacity")
    capv = getattr(cap, "value", None) if cap is not None else (state.get("capacity_proposal") or {}).get("value")
    method = (getattr(cap, "method", "") or getattr(cap, "rung", "")) if cap is not None else \
        (state.get("capacity_proposal") or {}).get("method", "")
    capci = getattr(cap, "ci", None) if cap is not None else (state.get("capacity_proposal") or {}).get("ci")
    rec.items.append(capacity_item(state, capv, method, capci))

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
