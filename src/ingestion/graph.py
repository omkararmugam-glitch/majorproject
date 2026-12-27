"""The ingestion graph: any uploaded PV dataset to a cleaned, parameterised, decision-traced record with no human input.

        INSPECT -> PLAN -> EXECUTE -> ASSESS --(adapt)--> ADAPT --> EXECUTE      (one retry at most)
                                         \\--(report)--> REPORT -> END

Conditional edges exist in exactly one place, ASSESS. A refused dataset still walks INSPECT -> PLAN -> EXECUTE (each
records "skipped: refused") so that the one routing decision stays in ASSESS.

Role separation (the same as the question-answering graph): the DATA and the PHYSICS decide every number (src.physics,
src.ingestion.ladders, src.qc); this graph decides which path to take and when to retry; no LLM is called anywhere in it.

Refusal, these five only: no parseable timestamp column; no power or energy column; no daylight rows; fewer days than
the training minimum; two unit scales in one column. A file with a timestamp and power but NO irradiance is not
refused: it runs the T0 (power-only) branch (src.ingestion.power_only): structural cleaning, the physics bounds that
need no irradiance, daylight from stated coordinates or the record's own noise floor, and a capacity PROPOSAL. Every
output that needs irradiance is refused by the tier record (src.ingestion.tiers), never computed.

A long record sampled faster than CFG.TRAIN_BLOCK_MINUTES is averaged to blocks of that length AFTER the intake (the
repair ladder and every row-level defect check run at the native resolution) and before cleaning and training; the
trace records it (``resampled``). Every other problem degrades a rung and is named. A unit or scale
defect is first put through the repair ladder (src.cleaning.repair: detect, propose, TEST against the data, apply only
on a pass); "two unit scales in one column" now refuses only when a REQUIRED field stays unusable after every candidate
repair failed. ``disabled_repairs`` re-runs the graph with those repairs reverted (their rows quarantined instead).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict

import numpy as np
import pandas as pd

from src import physics as PH
from src import qc as Q
from src.config import CFG
from src.ingestion import ladders as L
from src.schema import IRRADIANCE, MODULE_TEMP, POWER, TIMESTAMP, ColumnMapping

REFUSALS = ("No parseable timestamp column", "No power or energy column", "No daylight rows", "Too few rows to train",
            "Mixed units in one column")
SUPPRESSIBLE = ("ratio_high", "ratio_low", "temp_inversion_midday", "stuck_sensor", Q.STUCK_IRRADIANCE)


class IngestState(TypedDict, total=False):
    raw: Any
    site_sheet: Optional[dict]
    name: str
    site_id: Optional[str]
    confirmed_mapping: Optional[dict]        # the user's confirmed mapping (UI step 2); None = accept the detection
    disabled_repairs: list                   # repair ids a person reverted (src.cleaning.repair)
    mapping: Any
    intake_raw: Any
    intake: Any
    fixed: Any                               # the intake-fixed raw frame (own column names)
    canonical: Any
    power_signs: dict
    minutes: Optional[float]
    kinds: dict
    ladders: dict                            # ladder name -> Rung
    daylight: Any
    clearsky_poa: Any
    plan: dict
    checks: list
    limits: dict
    clean: Any
    report: Any
    pr: dict
    findings: list
    adaptations: list
    corrections: dict
    attempt: int
    route: str
    status: str
    refusal: Optional[dict]
    trace: list
    result: dict
    power_only: bool                         # T0: no irradiance column
    power_only_daylight: dict
    capacity_proposal: dict
    t0_checks: list
    resampled: Optional[dict]


class NodeFailure(Exception):
    """An exception inside one node, carrying the node's name (``run`` turns it into an error RESULT)."""

    def __init__(self, node: str, exc: BaseException, trace: list):
        super().__init__(f"{node}: {type(exc).__name__}: {exc}")
        self.node, self.exc, self.trace = node, exc, trace


NODE_STAGE = {"INSPECT": "inspecting the columns (mapping, units, leakage)", "PLAN": "planning the checks",
              "EXECUTE": "running the cleaning checks", "ASSESS": "assessing the cleaning result",
              "ADAPT": "adapting the checks", "REPORT": "writing the cleaning report"}


def _node(name):
    def deco(fn):
        def run(state: IngestState) -> dict:
            t = time.perf_counter()
            try:
                out = fn(state) or {}
            except NodeFailure:
                raise
            except Exception as exc:  # noqa: BLE001  (named, then turned into an error result by run())
                raise NodeFailure(name, exc, list(state.get("trace", []))) from exc
            step = {"node": name, "latency_s": round(time.perf_counter() - t, 3), **out.pop("_step", {})}
            out["trace"] = list(state.get("trace", [])) + [step]
            return out
        run.__name__ = f"{name.lower()}_node"
        return run
    return deco


def _refused(state: IngestState) -> bool:
    return bool(state.get("refusal"))


# --------------------------------------------------------------------------- INSPECT
def _auto_mapping(df: pd.DataFrame, name: str) -> ColumnMapping:
    """The detected mapping, VERIFIED by physics (src.ingestion.mapping_check): every candidate assignment is scored
    against what the quantity must do, and each field takes its best-scoring column, never a value from another file.
    A required field whose top two candidates score within the stated margin is a tie: the provisional top scorer is
    assigned and ``choices[field]["tie"]`` is set, so the caller (Data) asks a person before anything is trained."""
    from src.ingestion import mapping_check as MC
    from src.schema import detect_schema
    m = detect_schema(df, source_name=name)
    MC.apply(df, m, MC.verify(df, m))
    m.confirm_conversions()
    if not m.missing_required:
        m.confirm()
        m.choices["_acceptance"] = {"chosen": "automatic (pre-filled default)", "candidates": []}
    return m


ENERGY_ALIASES = ("energy", "eac", "edc", "yield", "generation", "production", "meter", "export", "kwh", "wh")
POWER_UNIT_TOKENS = ("w", "kw", "mw", "watt", "watts", "kilowatt", "kilowatts")


def states_power(name) -> bool:
    """The name says POWER, not energy: the word 'power', or a power unit (W, kW, MW) as a token, and no energy unit.
    'ac_power_metered_kw' contains 'meter' but is a power reading in kW; it is never read as energy."""
    from src.schema import base_name
    toks = [x.lower() for x in re.split(r"[^0-9A-Za-z]+", base_name(name)) if x]
    if any(x in ("wh", "kwh", "mwh") for x in toks):
        return False
    return "power" in toks or any(x in POWER_UNIT_TOKENS for x in toks)


def power_from_energy(df: pd.DataFrame, tcol: str) -> tuple[Optional[pd.DataFrame], str]:
    """An energy column (per interval, or a cumulative meter) as mean power over each interval: P = dE / dt.

    The unit must be stated in the column name (Wh or kWh): a bare number could be either, and a 1000x error is never
    guessed. A non-decreasing column is a cumulative meter and is differenced first. Returns (frame with
    ``power_from_energy_W`` added, note) or (None, why)."""
    from src.schema import normalize_name
    t = pd.to_datetime(df[tcol], errors="coerce", format="mixed")
    order = np.argsort(t.to_numpy(), kind="stable")
    unitless = None
    for c in df.columns:
        n = normalize_name(c)
        if not any(a in n for a in ENERGY_ALIASES) or not pd.api.types.is_numeric_dtype(df[c]) or states_power(c):
            continue
        scale = 1000.0 if "kwh" in n else 1.0 if n.endswith("wh") or "wh" in n.replace("kwh", "") else None
        if scale is None:                             # remembered; a later column may state its unit
            unitless = unitless or (f"'{c}' looks like an energy column but its unit (Wh or kWh) is not stated in its "
                                    "name, so it is not converted. Fix: name it e.g. energy_kwh")
            continue
        e = pd.to_numeric(df[c], errors="coerce").iloc[order] * scale
        tt = t.iloc[order]
        cumulative = bool((e.diff().dropna() >= 0).mean() > 0.99 and e.max() > 10 * e.diff().dropna().max())
        de = e.diff() if cumulative else e
        dt_h = tt.diff().dt.total_seconds() / 3600.0
        p = (de / dt_h).where(dt_h > 0)
        out = df.copy()
        out.loc[p.index, "power_from_energy_W"] = p.to_numpy()
        return out, (f"power derived from {'cumulative meter' if cumulative else 'per-interval energy'} '{c}' "
                     f"({'kWh' if scale == 1000 else 'Wh'}) as mean power dE/dt over each interval")
    return None, unitless or "no energy column either"


@_node("INSPECT")
def inspect_node(state: IngestState) -> dict:
    from src.cleaning.intake import intake_mapped, intake_raw
    from src.ingest import parse_raw, prepare
    from src.leakage import annotate_mapping
    from src.profiler import tentative_canonical
    raw = state["raw"]
    disabled = tuple(state.get("disabled_repairs") or ())
    df, r1 = intake_raw(raw, disabled=disabled)
    if state.get("confirmed_mapping"):
        m = ColumnMapping.from_dict(state["confirmed_mapping"])
    else:
        m = _auto_mapping(df, state.get("name", "upload"))
    out: dict = {"intake_raw": r1, "mapping": m}
    if TIMESTAMP not in m.columns:
        r1.refuse("No parseable timestamp column", len(df), "no column parses as dates. Fix: include a time column")
        return {**out, "refusal": r1.refusal, "_step": {"refused": r1.refusal["rule"]}}
    energy_note = None
    if POWER not in m.columns and not state.get("confirmed_mapping"):
        derived, energy_note = power_from_energy(df, m.source(TIMESTAMP))
        if derived is not None:                       # an energy-only file: mean power per interval, then as usual
            df = derived
            m = _auto_mapping(df, state.get("name", "upload"))
            if POWER not in m.columns and "power_from_energy_W" in df:
                m.columns[POWER], m.units[POWER] = "power_from_energy_W", "W"
                m._refresh_auxiliary([str(c) for c in df.columns])
            r1.add("Energy column converted to power", 1, "fixed", energy_note)
            out["mapping"] = m
    if POWER not in m.columns:
        why = "; ".join(f"{r['column']}: {r['reason']}" for r in m.rejected if r["canonical"] == POWER)
        if energy_note:
            why = (why + "; " if why else "") + energy_note
        r1.refuse("No power or energy column", 0, "no column is recognisable as power or energy"
                  + (f" ({why})" if why else "") + ". Fix: include the measured power (W or kW) column")
        return {**out, "refusal": r1.refusal, "_step": {"refused": r1.refusal["rule"]}}
    power_only = IRRADIANCE not in m.columns
    if power_only:                            # T0: accepted with baselines only; nothing that needs irradiance runs
        m.power_only = True
        r1.add("No irradiance column (tier T0)", 0, "reported", "power only: physics-based cleaning, the performance "
               "model, PVWatts and intervals are refused; baselines are measured")
    if not m.confirmed:
        m.confirm()
    mapped = tentative_canonical(df, m)
    annotate_mapping(mapped, m)
    # Preserve evidence before any quarantine or resampling, without changing the series.
    if POWER in mapped:
        power = pd.to_numeric(mapped[POWER], errors="coerce")
        finite = power[np.isfinite(power)]
        out["power_signs"] = {"observed": len(finite), "negative": int((finite < 0).sum())}
    del mapped
    fixed, r2 = intake_mapped(df, m, defer_volume=True, disabled=disabled)
    out.update(intake=r2, fixed=fixed)
    if r2.refusal:
        return {**out, "refusal": r2.refusal, "_step": {"refused": r2.refusal["rule"]}}
    for c in r2.dropped_features:
        m.resolve(c, None)
    m.confirm()
    can, _ = prepare(parse_raw(fixed, m.source(TIMESTAMP)), m, detect_leakage=False)
    minutes = L.dominant_minutes(can[TIMESTAMP])
    can, resampled = block_average(can, minutes)
    if resampled:
        minutes = float(resampled["to_minutes"])
    out.update(power_only=power_only, resampled=resampled)
    if power_only:
        return {**out, "canonical": can, "minutes": minutes, "kinds": {},
                "_step": {"rows": len(can), "columns": m.columns, "sampling_minutes": minutes, "tier": "T0",
                          "resampled": resampled}}
    kinds = {IRRADIANCE: L.stated_irradiance_kind(m.source(IRRADIANCE)) or "unknown"}
    for c in m.auxiliary:                     # other irradiance components in the file (GHI beside POA, DHI, DNI)
        k = L.stated_irradiance_kind(c)
        if k and c in can and pd.api.types.is_numeric_dtype(can[c]):
            kinds[c] = k
    return {**out, "canonical": can, "minutes": minutes, "kinds": kinds,
            "_step": {"rows": len(can), "columns": m.columns, "sampling_minutes": minutes, "irradiance_kinds": kinds,
                      "leakage": sorted(m.leakage), "resampled": resampled}}


def block_average(can: pd.DataFrame, minutes: Optional[float]) -> tuple[pd.DataFrame, Optional[dict]]:
    """A record longer than CFG.LARGE_RECORD_ROWS sampled faster than CFG.TRAIN_BLOCK_MINUTES: the mean of each
    block of that length (block start as its timestamp). A block keeps a value only when at least half of its expected
    samples are present (otherwise NaN: never a mean of a few readings standing for the block). Numeric columns only;
    a non-numeric column takes the block's first value. Each block is its own past and future: nothing crosses one."""
    blk = CFG.TRAIN_BLOCK_MINUTES
    large = len(can) > CFG.LARGE_RECORD_ROWS
    sub_minute = bool(minutes) and minutes < CFG.SUBMINUTE_BLOCK_MINUTES
    if not minutes or minutes >= blk or not (large or sub_minute):
        return can, None
    if not large:                     # a short sub-minute record (5-s, 10-s logging): 1-min means, still a fine step
        blk = CFG.SUBMINUTE_BLOCK_MINUTES
    t = pd.to_datetime(can[TIMESTAMP])
    key = t.dt.floor(f"{blk}min")
    num = [c for c in can.columns if c != TIMESTAMP and pd.api.types.is_numeric_dtype(can[c])
           and not pd.api.types.is_bool_dtype(can[c])]
    other = [c for c in can.columns if c not in num and c != TIMESTAMP]
    g = can.groupby(key.to_numpy())
    mean, count = g[num].mean(), g[num].count()
    need = max(1, int(np.ceil(0.5 * blk / minutes)))
    mean = mean.where(count >= need)
    out = mean
    if other:
        out = out.join(g[other].first())
    out = out.reset_index().rename(columns={"index": TIMESTAMP})
    out = out[[TIMESTAMP] + [c for c in can.columns if c != TIMESTAMP]]
    rec = {"from_minutes": float(minutes), "to_minutes": blk, "rows_before": int(len(can)), "rows_after": int(len(out)),
           "min_samples_per_block": need,
           "why": (f"{len(can):,} rows at {minutes:g} min > {CFG.LARGE_RECORD_ROWS:,}" if large else
                   f"sub-minute sampling ({minutes * 60:.0f} s)") + f": averaged to {blk}-min blocks "
                  "after the intake, before cleaning and training (training time grows with rows; a sub-minute "
                  "step is finer than any forecast or weather input, and is averaged in every case)"}
    return out, rec


# --------------------------------------------------------------------------- PLAN
@_node("PLAN")
def plan_node(state: IngestState) -> dict:
    if _refused(state):
        return {"_step": {"skipped": "refused"}}
    from src.cleaning.intake import volume_checks
    can, raw = state["canonical"], state["raw"]
    if state.get("power_only"):
        from src.ingestion import power_only as PO
        rung, day = PO.daylight(can, raw, state["minutes"])
        volume_checks(state["intake"], can[TIMESTAMP], day, rung["rung"])
        prop = PO.capacity_proposal(can, day)
        plan = {"tier": "T0 (power only)", "physics_cleaning": "refused: no irradiance column",
                "performance_ratio_checks": "refused: no irradiance column",
                "daylight": rung["rung"], "capacity": "proposed, needs confirmation"}
        out = {"ladders": {}, "daylight": day, "power_only_daylight": rung, "capacity_proposal": prop, "plan": plan,
               "_step": {"plan": plan}}
        if state["intake"].refusal:
            out["refusal"] = state["intake"].refusal
        return out
    stated = state["kinds"][IRRADIANCE]
    tz_off = state["intake"].clock_offset_hours           # a naive clock's UTC offset, confirmed by the repair ladder
    ghi_col = next((c for c, k in state["kinds"].items() if k == "ghi" and c != IRRADIANCE), None)
    loc, kind = L.location(raw, can, IRRADIANCE, state["minutes"], stated if stated != "unknown" else None, tz_off,
                           ghi_col=ghi_col, site_sheet=state.get("site_sheet"))
    kinds = {**state["kinds"], IRRADIANCE: kind.value}
    day_rung, day = L.daylight(can, loc, state["minutes"])
    volume_checks(state["intake"], can[TIMESTAMP], day, day_rung.rung)
    cap, gam = L.capacity_and_gamma(raw, can, day)
    tol, cs = L.enhancement_tolerance(can, loc, kind.value)
    ladders = {r.ladder: r for r in (loc, kind, day_rung, cap, gam, tol)}
    plan = {
        "solar_geometry_checks": "run" if loc.value else "could not run: location not established",
        "qcrad_component_limits": "run" if loc.value and kind.value in ("ghi", "dhi", "dni") else
                                  ("not applicable: POA (loose Sa bound and clear-sky bound instead)"
                                   if kind.value == "poa" else "could not run: " +
                                   ("location not established" if not loc.value else "irradiance kind unknown")),
        "consistency_tests": "run" if {"ghi", "dhi", "dni"} <= set(kinds.values()) else
                             "could not run: needs GHI, DHI and DNI",
        "performance_ratio_checks": "run" if cap.value else "could not run: no capacity",
        "thermal_term": "fitted" if gam.value is not None else "none",
    }
    out = {"kinds": kinds, "ladders": ladders, "daylight": day, "clearsky_poa": cs, "plan": plan,
           "_step": {"plan": plan, "rungs": {k: v.rung for k, v in ladders.items()}}}
    if state["intake"].refusal:
        out["refusal"] = state["intake"].refusal
    return out


# --------------------------------------------------------------------------- EXECUTE
def _quantum(p: pd.Series) -> Optional[float]:
    u = np.unique(pd.to_numeric(p, errors="coerce").dropna().round(6))
    d = np.diff(u)
    d = d[d > 1e-6]
    if not len(d):
        return None
    q = float(np.min(d))
    return q if np.allclose(u / q, np.round(u / q), atol=1e-3) else None


@_node("EXECUTE")
def execute_node(state: IngestState) -> dict:
    if _refused(state):
        return {"_step": {"skipped": "refused"}}
    from src.cleaning.record import clean, cleaning_limits
    if state.get("power_only"):
        from src.ingestion import power_only as PO
        clean_df, report, checks = PO.clean(state["canonical"], state["daylight"], state["minutes"])
        return {"checks": [], "t0_checks": checks, "limits": {}, "clean": clean_df, "report": report, "pr": {},
                "_step": {"tier": "T0", "rows_trainable": report.rows_trainable, "flagged": report.flagged_counts}}
    can, m, lad = state["canonical"], state["mapping"], state["ladders"]
    corr = state.get("corrections", {})
    if corr.get("capacity"):
        lad = {**lad, "capacity": corr["capacity"]}
    cap = lad["capacity"].value
    kinds, loc = state["kinds"], lad["location"]
    zen = Q.zenith(can[TIMESTAMP], loc.value["latitude"], loc.value["longitude"],
                   loc.value.get("utc_offset_hours") or 0.0) if loc.value else None
    values = {c: can[c] for c in kinds if c in can}
    tol = lad["cloud-enhancement tolerance"].value
    checks = Q.irradiance_checks(values, kinds, can[TIMESTAMP], zen, clearsky_poa=state.get("clearsky_poa"),
                                 enhancement_tolerance=tol)
    checks += Q.weather_checks(can, can[IRRADIANCE], state["minutes"])
    checks += Q.power_checks(can, cap, kinds[IRRADIANCE], state["minutes"], zen)
    # quarantining checks the cleaner does not already run itself (it runs the physics bounds of temps, wind, power)
    own = {"bound_violation:ambient_temp", "bound_violation:module_temp", "bound_violation:wind_speed",
           "bound_violation:power"}
    extra = {c.rule: c.mask for c in checks if c.state == Q.RAN and c.action == Q.QUARANTINE and c.rule
             and c.rule not in own and c.mask is not None}
    w = lad["daylight window"].extra
    limits = cleaning_limits(cap, sampling_minutes=state["minutes"] or 60.0,
                             inversion_hours={"legit": w.get("after_sunrise_hours", []),
                                              "midday": w.get("midday_hours", [])},
                             power_quantum_w=_quantum(can[POWER]), rule_version="auto-1")
    limits.update(extra_flags=extra, night=~state["daylight"], suppress=list(corr.get("suppress", [])))
    clean_df, report = clean(can, m, limits)
    day = state["daylight"].reindex(clean_df.index).fillna(False).to_numpy()
    tr = clean_df.loc[clean_df["is_trainable"].to_numpy() & day]
    pr = {"capacity_w": cap, "median": None, "n_rows": 0}
    if cap:
        rows = Q.performance_ratio_rows(tr[POWER], tr[IRRADIANCE], cap).dropna()
        pr.update(Q.performance_ratio(tr[POWER], tr[IRRADIANCE], cap,
                                      module_temp_c=tr[MODULE_TEMP] if MODULE_TEMP in tr else None,
                                      gamma_per_c=lad["temperature coefficient"].value))
        pr.update(median=float(rows.median()) if len(rows) else None, n_rows=int(len(rows)))
    return {"checks": checks, "limits": limits, "clean": clean_df, "report": report, "pr": pr,
            "ladders": lad if corr.get("capacity") else state["ladders"],
            "_step": {"attempt": state.get("attempt", 0), "capacity_w": cap, "pr_median": pr["median"],
                      "rows_trainable": report.rows_trainable, "flagged": report.flagged_counts}}


# --------------------------------------------------------------------------- ASSESS (the one conditional edge)
@_node("ASSESS")
def assess_node(state: IngestState) -> dict:
    if _refused(state):
        return {"route": "report", "status": "refused", "findings": [], "_step": {"route": "report (refused)"}}
    if state.get("power_only"):               # T0: nothing to adapt (no capacity fit, no PR, no thermal term)
        ran = [c for c in state.get("t0_checks", []) if c["state"] == "ran"]
        status = "ok" if ran and sum(c["n_evaluated"] for c in ran) else "failed: checks not running"
        return {"route": "report", "status": status, "findings": [], "_step": {"route": "report (T0)"}}
    findings, corrections = [], {}
    attempt = state.get("attempt", 0)
    lad, pr, rep, checks = state["ladders"], state["pr"], state["report"], state["checks"]
    n_day = int(state["daylight"].sum())
    # 1. PR median far from 1: the capacity is wrong, not the rows
    lo, hi = PH.PR_MEDIAN_PLAUSIBLE
    if pr.get("median") is not None and not lo <= pr["median"] <= hi:
        findings.append({"symptom": f"performance-ratio median {pr['median']:.3f} outside {lo}-{hi}",
                         "diagnosis": "the capacity is wrong, not the data", "action": "re-derive capacity, retry"})
        corrections["capacity"] = _rederive_capacity(state)
    # 2. a rule flagging an implausible share of the daylight rows is miscalibrated for this dataset
    for rule, n in rep.flagged_counts.items():
        if rule in SUPPRESSIBLE and n_day and n / n_day > CFG.RULE_MAX_SHARE:
            findings.append({"symptom": f"{rule} flags {n / n_day:.1%} of daylight rows",
                             "diagnosis": "rule miscalibrated for this dataset", "action": "suppress it, report, continue"})
            corrections.setdefault("suppress", list(state.get("corrections", {}).get("suppress", []))).append(rule)
    # 3. temperature coefficient outside the physical band: contaminated fit or mis-mapped column
    g = lad["temperature coefficient"]
    if g.value is not None and not PH.TEMP_COEFF_PLAUSIBLE[0] <= g.value <= PH.TEMP_COEFF_PLAUSIBLE[1]:
        findings.append({"symptom": f"fitted temperature coefficient {100 * g.value:.3f} %/°C outside "
                                    f"{100 * PH.TEMP_COEFF_PLAUSIBLE[0]:g} to {100 * PH.TEMP_COEFF_PLAUSIBLE[1]:g} %/°C",
                         "diagnosis": "contaminated fit or mis-mapped temperature column",
                         "action": "drop the thermal term, report"})
    # 4. near-zero flag rate on every check: the checks are not running -> fail loudly
    ran = [c for c in checks if c.state == Q.RAN]
    evaluated = sum(c.n_evaluated for c in ran)
    hits = sum(c.n_flagged for c in ran) + sum(v for k, v in rep.flagged_counts.items()
                                                if k not in ("any_flag_total", "night"))
    n = len(state["canonical"])
    status = "ok"
    if not ran or evaluated == 0 or (n >= CFG.NEAR_ZERO_MIN_ROWS and hits / max(evaluated, 1) < CFG.NEAR_ZERO_RATE):
        findings.append({"symptom": f"{len(ran)} checks ran over {evaluated} values and flagged {hits}",
                         "diagnosis": "the checks are not running", "action": "FAIL LOUDLY: training blocked"})
        status = "failed: checks not running"
    for f in findings:
        f["attempt"] = attempt
    route = "adapt" if corrections and attempt < CFG.GRAPH_MAX_RETRIES and status == "ok" else "report"
    if corrections and route == "report" and attempt >= CFG.GRAPH_MAX_RETRIES:
        findings.append({"symptom": "a correction is still indicated after the one permitted retry",
                         "diagnosis": "reported, not retried again", "action": "report"})
    return {"findings": list(state.get("findings", [])) + findings, "route": route, "status": status,
            "corrections": corrections or
            state.get("corrections", {}), "_step": {"route": route, "findings": [f["symptom"] for f in findings]}}


def _rederive_capacity(state: IngestState) -> L.Rung:
    """Refit the capacity on the CLEANED rows, one rung below the one that produced the implausible PR."""
    can = state["canonical"].copy()
    can["quality_flag"] = state["clean"]["quality_flag"].reindex(can.index).fillna("night")
    cur = state["ladders"]["capacity"].level
    cap, _ = L.capacity_and_gamma(state["raw"], can, state["daylight"], start_level=max(2, cur + 1) if cur >= 2
                                  else 2)
    cap.tried = cap.tried + [f"ASSESS: rung '{state['ladders']['capacity'].rung}' gave capacity "
                             f"{state['ladders']['capacity'].value} and an implausible PR median; refitted on cleaned rows"]
    return cap


def choose(state: IngestState) -> str:
    return state["route"]


# --------------------------------------------------------------------------- ADAPT
@_node("ADAPT")
def adapt_node(state: IngestState) -> dict:
    corr = state["corrections"]
    rec = {"attempt": state.get("attempt", 0) + 1, "triggered_by": [f["symptom"] for f in state["findings"]],
           "applied": {k: (v.record() if isinstance(v, L.Rung) else v) for k, v in corr.items()}}
    return {"attempt": state.get("attempt", 0) + 1, "adaptations": list(state.get("adaptations", [])) + [rec],
            "_step": {"applied": list(corr)}}


# --------------------------------------------------------------------------- REPORT
def monitoring_measurements(state: IngestState) -> dict:
    """What the dataset measures (the measured quantities only). No IEC 61724-1 monitoring class is assigned and no
    clause or table of it is cited: the standard's text was not read."""
    can, kinds = state.get("canonical"), state.get("kinds", {})
    if can is None:
        return {}
    have = set(can.columns)
    return {"in_plane_irradiance": kinds.get(IRRADIANCE) == "poa", "horizontal_irradiance": "ghi" in kinds.values(),
            "module_temperature": MODULE_TEMP in have, "ambient_temperature": "ambient_temp" in have,
            "wind_speed": "wind_speed" in have, "recording_interval_minutes": state.get("minutes"),
            "class": None, "class_note": "IEC 61724-1 not read: no monitoring class assigned"}


@_node("REPORT")
def report_node(state: IngestState) -> dict:
    lad = state.get("ladders", {})
    gam = lad.get("temperature coefficient")
    thermal_dropped = any("temperature coefficient" in f["symptom"] for f in state.get("findings", []))
    degradations = []
    for r in lad.values():
        if r.level > 1:
            degradations.append(f"{r.ladder}: {r.rung}")
    if thermal_dropped:
        degradations.append("thermal term dropped (temperature coefficient implausible)")
    defects = (state["intake_raw"].table() if state.get("intake_raw") else []) + (
        state["intake"].table() if state.get("intake") else [])
    from src.cleaning.repair import summary as repair_summary
    repairs = (state["intake_raw"].repairs if state.get("intake_raw") else []) + (
        state["intake"].repairs if state.get("intake") else [])
    rep = state.get("report")
    body = {
        "site_id": state.get("site_id"), "dataset": state.get("name"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "refused" if _refused(state) else state.get("status", "ok"),
        "refusal": state.get("refusal"),
        "mapping": state["mapping"].columns if state.get("mapping") is not None else {},
        "irradiance_kinds": state.get("kinds", {}),
        "ladders": [r.record() for r in lad.values()],
        "thermal_term": None if (thermal_dropped or not gam or gam.value is None) else "fitted",
        "checks": [c.record() for c in state.get("checks", [])],
        "defects": defects,
        "power_signs": state.get("power_signs") or {},
        "repairs": repairs, "repair_summary": repair_summary(repairs),
        "disabled_repairs": list(state.get("disabled_repairs") or []),
        "quarantined_rows": int(len(state["intake"].quarantine_frame())) if state.get("intake") else 0,
        "imputed": state["intake"].imputed if state.get("intake") else {},
        "imputed_rows": len(state["intake"].imputed_times) if state.get("intake") else 0,
        "columns_dropped": state["intake"].columns_dropped if state.get("intake") else [],
        "co_null_groups": state["intake"].co_null if state.get("intake") else [],
        "trailing_weather_rows": state["intake"].trailing_weather_rows if state.get("intake") else 0,
        "rows": {"in": int(len(state["raw"])), "trainable": int(rep.rows_trainable) if rep else 0,
                 "flagged": dict(rep.flagged_counts) if rep else {}},
        "plan": state.get("plan", {}), "findings": state.get("findings", []),
        "adaptations": state.get("adaptations", []), "performance_ratio": state.get("pr", {}),
        "monitoring": monitoring_measurements(state), "degradations": degradations,
        "cleaning_rule_version": (state.get("limits") or {}).get("rule_version"),
        "tier_file": ("T0" if state.get("power_only") else None), "power_only_checks": state.get("t0_checks") or [],
        "capacity_proposal": state.get("capacity_proposal"), "resampled": state.get("resampled"),
        "nodes": [s["node"] for s in state.get("trace", [])] + ["REPORT"],
        "llm_calls": 0,
    }
    body["trace_id"] = hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return {"result": body, "_step": {"status": body["status"], "trace_id": body["trace_id"]}}


# --------------------------------------------------------------------------- graph
NODES = (("INSPECT", inspect_node), ("PLAN", plan_node), ("EXECUTE", execute_node), ("ASSESS", assess_node),
         ("ADAPT", adapt_node), ("REPORT", report_node))


def build():
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(IngestState)
    for name, fn in NODES:
        g.add_node(name, fn)
    g.add_edge(START, "INSPECT")
    g.add_edge("INSPECT", "PLAN")
    g.add_edge("PLAN", "EXECUTE")
    g.add_edge("EXECUTE", "ASSESS")
    g.add_conditional_edges("ASSESS", choose, {"adapt": "ADAPT", "report": "REPORT"})   # the only conditional edge
    g.add_edge("ADAPT", "EXECUTE")
    g.add_edge("REPORT", END)
    return g.compile()


_GRAPH = None


def run(raw: pd.DataFrame, name: str, site_id: Optional[str] = None,
        confirmed_mapping: Optional[ColumnMapping] = None, disabled_repairs=(), site_sheet=None) -> IngestState:
    """Run the graph. Returns the final state; ``state["result"]`` is the decision trace (JSON-serialisable).
    ``disabled_repairs``: repair ids to revert (src.cleaning.repair); the ladder treats each as failed."""
    global _GRAPH
    _GRAPH = _GRAPH or build()
    try:
        return _GRAPH.invoke({"raw": raw, "site_sheet": site_sheet, "name": name, "site_id": site_id,
                              "attempt": 0, "trace": [],
                              "confirmed_mapping": confirmed_mapping.to_dict() if confirmed_mapping else None,
                              "disabled_repairs": sorted(disabled_repairs or ())})
    except Exception as exc:  # noqa: BLE001  (never a raw traceback for the caller: an error or refusal RESULT)
        return failure_state(raw, name, exc)


def failure_state(raw, name: str, exc: BaseException) -> IngestState:
    """The final state of a run that raised: ``result.status`` is "error" (an internal error: counted as a failure,
    never as a refusal) or "refused" (a domain refusal raised inside a node), with a specific reason from
    ``src.errors.explain``; the traceback is logged and kept in ``refusal["traceback"]``, never displayed."""
    import logging
    import traceback as tb

    from src.errors import explain
    node = exc.node if isinstance(exc, NodeFailure) else None
    inner = exc.exc if isinstance(exc, NodeFailure) else exc
    stage = f"{NODE_STAGE.get(node, 'running the ingestion graph')} ({node or 'graph'})"
    e = explain(inner, stage)
    text = "".join(tb.format_exception(type(inner), inner, inner.__traceback__))
    logging.getLogger(__name__).error("ingestion graph failed at %s:\n%s", node or "graph", text)
    refusal = {"rule": e["rule"], "detail": e["detail"], "count": 0, "action": e["action"], "error": e["error"],
               "exception": e["exception"], "node": node, "traceback": text}
    status = "error" if e["error"] else "refused"
    trace = list(getattr(exc, "trace", []) or []) + [{"node": node or "graph", "failed": e["exception"]}]
    return {"raw": raw, "name": name, "refusal": refusal, "trace": trace, "status": status,
            "result": {"status": status, "refusal": refusal, "findings": [], "trace": trace}}


def save_trace(state: IngestState, site_dir) -> None:
    """Persist the decision trace and the quarantine beside the site's other artifacts (artifacts/sites/<site_id>/)."""
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "decision_trace.json").write_text(json.dumps(state["result"], indent=2, default=str,
                                                             ensure_ascii=False), encoding="utf-8")
    if state.get("intake") is not None:
        q = state["intake"].quarantine_frame()
        if len(q):
            q.astype(str).to_csv(site_dir / "quarantine.csv", index=False)
