"""Section 9 — flag, never delete.

``clean(df)`` takes a CANONICAL frame (src/schema.py), keeps every input row, drops only
constant/redundant auxiliary columns, and adds ``quality_flag`` (``"|"``-joined rule names,
empty when clean) and ``is_trainable``. Every exclusion is attributable to a named rule
recorded in the ``CleaningReport``.

Persistence: the clean parquet is written in the dataset's OWN column names (through its
``ColumnMapping``) and read back in canonical names, so the file is byte-identical to the one the
pre-canonical pipeline produced for the 2010 data.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.contracts import CleaningReport
from src.schema import AMBIENT_TEMP, ENV_COLUMNS, IRRADIANCE, MODULE_TEMP, ColumnMapping
from src.utils.io import save_json, save_parquet
from src.utils.logging_setup import get_logger
from src.utils.timeseries import value_at_offset
from src import validate as V

log = get_logger(__name__)

FLAG_COL = "quality_flag"
TRAINABLE_COL = "is_trainable"

# Rule names (the vocabulary of quality_flag)
R_NULL_TARGET = "null_target"
R_BOUND = "bound_violation:{col}"
R_RATIO_HIGH = "ratio_high"
R_RATIO_LOW = "ratio_low"
R_TEMP_INVERSION = "temp_inversion_midday"
R_STUCK = "stuck_sensor"
R_OUTAGE = "outage"               # set by src.qc (near-zero power at high irradiance), read by the ratio rule


LIMIT_KEYS = ("rule_version", "rated_capacity_w", "power_bounds", "ratio_hard_max", "bounds", "sampling_minutes",
              "inversion_hours", "power_quantum_w", "flag_rate_policy")
"""Every per-dataset value the cleaner reads, passed in by the caller. There is no default dataset: ``clean`` without
limits raises. Optional keys: ``extra_flags`` ({rule: bool Series}, the standards checks of src.qc that quarantine),
``ratio_min_irradiance`` (the ratio rule runs only at or above it), ``suppress`` (rules ASSESS found miscalibrated for
this dataset: not applied, reported), ``night`` (bool Series: outside the daylight window, kept, excluded)."""


class CleaningAbort(RuntimeError):
    """Raised when a cleaning rule is too aggressive (flags > ABORT_FLAGGED_FRACTION)."""


# --------------------------------------------------------------------------- helpers
def _add_flag(df: pd.DataFrame, mask: pd.Series, rule: str) -> int:
    """Append ``rule`` to ``quality_flag`` where ``mask`` is True. Returns rows hit."""
    mask = mask.fillna(False).astype(bool)
    cur = df.loc[mask, FLAG_COL]
    df.loc[mask, FLAG_COL] = np.where(cur == "", rule, cur + "|" + rule)
    return int(mask.sum())


def ratio_reference(temp: pd.Series, ratio: pd.Series) -> pd.DataFrame:
    """Binned-median reference of ``ratio = power/irradiance`` versus temperature.

    Bins of ``RATIO_TEMP_BIN_WIDTH_C``; bins with fewer than
    ``RATIO_MIN_BIN_COUNT`` rows are discarded. Each kept bin contributes one
    knot (median temp, median ratio); the expectation is the linear
    interpolation between knots, clamped at the ends. Not a model — a lookup.

    Returns:
        DataFrame with columns ``temp_knot``, ``ratio_knot``, ``n``.
    """
    w = CFG.RATIO_TEMP_BIN_WIDTH_C
    bins = np.floor(temp / w) * w
    g = pd.DataFrame({"t": temp, "r": ratio, "b": bins}).dropna().groupby("b")
    ref = g.agg(temp_knot=("t", "median"), ratio_knot=("r", "median"), n=("r", "size"))
    ref = ref[ref["n"] >= CFG.RATIO_MIN_BIN_COUNT].reset_index(names="bin_start")
    return ref


def expected_ratio(temp: pd.Series, ref: pd.DataFrame) -> pd.Series:
    """Evaluate the reference expectation at each temperature."""
    return pd.Series(np.interp(temp, ref["temp_knot"], ref["ratio_knot"]), index=temp.index)


# --------------------------------------------------------------------------- steps
def _redundant_auxiliary(df: pd.DataFrame) -> dict[str, dict]:
    """Auxiliary columns that carry no information: constant, or exactly a calendar component of
    the timestamp. Canonical columns are never dropped."""
    from src.schema import CANONICAL
    t = df[CFG.TIME_COL]
    calendar = {"year": t.dt.year, "month": t.dt.month, "day": t.dt.day, "hour": t.dt.hour}
    out: dict[str, dict] = {}
    for col in df.columns:
        if col in CANONICAL:
            continue
        s = df[col]
        if s.nunique(dropna=False) <= 1:
            out[col] = {"n_unique": int(s.nunique()), "value": str(s.iloc[0]), "why": "constant"}
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            for part, ref in calendar.items():
                if bool((s == ref).all()):
                    out[col] = {f"equals_time_{part}": True, "why": f"reproducible from the timestamp ({part})"}
                    break
    return out


def _step_drop_columns(df: pd.DataFrame, report: CleaningReport, leakage: dict) -> pd.DataFrame:
    """Step 1 (RULE 2): drop constant and redundant auxiliary columns, after verifying they are."""
    evidence = _redundant_auxiliary(df)
    drop = list(evidence)
    df = df.drop(columns=drop)
    report.columns_dropped = drop
    report.notes.append({"rule": "drop_columns", "reason": "constant or reproducible from time",
                         "evidence": evidence,
                         "consequence": "constant identifiers (e.g. a single module, a single year) mean no "
                                        "cross-unit or degradation analysis is possible from this file"})
    report.notes.append({"rule": "leakage_columns_retained_in_file",
                         "columns": sorted(c for c in leakage if c in df.columns),
                         "detected_by": {c: v["rules"] for c, v in sorted(leakage.items())},
                         "reasons": {c: v["reason"] for c, v in sorted(leakage.items())},
                         "reason": "detected automatically (src/leakage.py); kept for audit only, never used "
                                   "as model features"})
    log.info("Step 1: dropped %s", drop)
    return df


def _step_duplicates(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Step 2: remove exact duplicate rows (expected 0)."""
    n_dup = int(df.duplicated().sum())
    if n_dup:
        df = df.drop_duplicates().reset_index(drop=True)
    report.duplicate_rows_removed = n_dup
    log.info("Step 2: exact duplicate rows = %d", n_dup)
    return df


def _step_null_target(df: pd.DataFrame, report: CleaningReport, leakage: dict) -> None:
    """Step 3 (RULE 6): flag null-target rows. No imputation, no deletion."""
    null = df[CFG.TARGET].isna()
    elec = sorted({c for c in leakage if c in df.columns} | {CFG.TARGET})
    env = [c for c in ENV_COLUMNS if c in df.columns]
    simultaneous = bool((df.loc[null, elec].isna().all(axis=1)).all())
    n = _add_flag(df, null, R_NULL_TARGET)
    report.null_target_rows = n
    report.flagged_counts[R_NULL_TARGET] = n
    days = sorted({d.isoformat() for d in df.loc[null, CFG.TIME_COL].dt.date})
    runs = (null != null.shift()).cumsum()[null]
    run_lengths = runs.value_counts().sort_index().tolist()
    report.notes.append({"rule": R_NULL_TARGET, "count": n,
                         "all_electrical_null_simultaneously": simultaneous,
                         "electrical_columns_checked": elec,
                         "environmental_complete_on_these_rows": bool(df.loc[null, env].notna().all().all()),
                         "distinct_days": days, "n_runs": len(run_lengths),
                         "run_lengths_rows": run_lengths,
                         "action": "flagged, excluded from training; target NOT imputed; row retained",
                         "interpretation": ("instrument outage (every electrical column missing together), not "
                                            "random missingness") if simultaneous and len(elec) > 1
                                           else "target missing"})
    log.info("Step 3: null target rows = %d across %d days", n, len(days))


def _step_bounds(df: pd.DataFrame, report: CleaningReport, bounds: dict, policy: str = "abort") -> None:
    """Step 4: flag physical-plausibility violations per column present (a None bound is open)."""
    for col, (lo, hi) in bounds.items():
        if col not in df.columns:
            continue
        mask = pd.Series(False, index=df.index)
        if lo is not None:
            mask |= df[col] < lo
        if hi is not None:
            mask |= df[col] > hi
        rule = R_BOUND.format(col=col)
        report.flagged_counts[rule] = _add_flag(df, mask, rule)
    report.notes.append({"rule": "bound_violation", "bounds": {k: v for k, v in bounds.items() if k in df.columns}})
    log.info("Step 4: bound violations %s",
             {k: v for k, v in report.flagged_counts.items() if k.startswith("bound")})
    frac = float((df[FLAG_COL] != "").mean())
    if policy == "abort" and frac > CFG.ABORT_FLAGGED_FRACTION:
        worst = max(((k, v) for k, v in report.flagged_counts.items() if k.startswith("bound")), key=lambda kv: kv[1])
        raise CleaningAbort(f"{frac:.1%} of rows already flagged after the bounds check ({worst[0]}: {worst[1]} rows): "
                            "the units, the column mapping or the rated capacity is probably wrong")


def _step_ratio(df: pd.DataFrame, report: CleaningReport, ratio_hard_max: Optional[float], sampling_minutes: float,
                policy: str = "abort", min_irradiance: Optional[float] = None) -> None:
    """Step 5: temperature-conditioned power/irradiance anomaly flag (MAD-based).

    Conditioned on module temperature; without it on air temperature; with neither the
    reference is unconditional (a single bin) — recorded, never a fabricated temperature.
    """
    ratio = df[CFG.TARGET] / df[IRRADIANCE]
    if min_irradiance is not None:                 # night and twilight: P / G is undefined or meaningless there
        ratio = ratio.where(df[IRRADIANCE] >= min_irradiance)
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    hard = np.inf if ratio_hard_max is None else ratio_hard_max
    eligible = (df[FLAG_COL] == "") & ratio.notna()
    cond_col = next((c for c in (MODULE_TEMP, AMBIENT_TEMP) if c in df.columns), None)
    temp = df[cond_col] if cond_col else pd.Series(0.0, index=df.index)
    ref = ratio_reference(temp[eligible], ratio[eligible])
    if ref.empty and eligible.any():               # no temperature bin is populated enough: one unconditional knot
        ref = pd.DataFrame({"bin_start": [0.0], "temp_knot": [float(temp[eligible].median())],
                            "ratio_knot": [float(ratio[eligible].median())], "n": [int(eligible.sum())]})
        cond_col = None
    exp = expected_ratio(temp, ref) if not ref.empty else pd.Series(np.nan, index=df.index)
    resid = ratio - exp
    mad = float(np.median(np.abs(resid[eligible] - np.median(resid[eligible]))))
    robust_sigma = 1.4826 * mad
    z = resid / robust_sigma

    df["ratio"] = ratio
    df["ratio_expected"] = exp
    df["ratio_robust_z"] = z
    df["gt_ramp_2step"] = (df[IRRADIANCE] - value_at_offset(
        df, IRRADIANCE, CFG.RAMP_LOOKBACK_STEPS * sampling_minutes, CFG.TIME_COL)).abs()

    outlier = ratio.notna() & ((z.abs() > CFG.RATIO_MAD_THRESHOLD) | (ratio > hard))
    high = outlier & ((resid > 0) | (ratio > hard))
    # an outage (src.qc) is counted under its own rule, never again as a low ratio
    outage = df[FLAG_COL].str.split("|").apply(lambda f: R_OUTAGE in f)
    low = outlier & ~high & ~outage
    n_high = _add_flag(df, high, R_RATIO_HIGH)
    n_low = _add_flag(df, low, R_RATIO_LOW)
    report.flagged_counts[R_RATIO_HIGH] = n_high
    report.flagged_counts[R_RATIO_LOW] = n_low

    ramp = df["gt_ramp_2step"] > CFG.RAMP_DGT_THRESHOLD
    frac = (n_high + n_low) / len(df)
    report.notes.append({
        "rule": "ratio_anomaly",
        "definition": "ratio = power/irradiance; expectation = linear interp of binned medians vs "
                      f"{cond_col or 'nothing (unconditional: no temperature column)'}; "
                      "z = (ratio - expectation) / (1.4826 * MAD); flag |z| > threshold OR ratio > hard max",
        "conditioned_on": cond_col,
        "reference_knots": ref.round(5).to_dict(orient="records"),
        "mad": round(mad, 6), "robust_sigma": round(robust_sigma, 6),
        "z_threshold": CFG.RATIO_MAD_THRESHOLD, "hard_max": ratio_hard_max,
        "n_ratio_above_hard_max": int((ratio > hard).sum()),
        "ratio_high": n_high, "ratio_low": n_low, "fraction_of_rows": round(frac, 5),
        "ratio_high_with_gt_ramp": int((high & ramp).sum()),
        "ratio_low_with_gt_ramp": int((low & ramp).sum()),
        "ramp_definition": f"|irradiance(t) - irradiance(t-{CFG.RAMP_LOOKBACK_STEPS * sampling_minutes:g}min)| "
                           f"> {CFG.RAMP_DGT_THRESHOLD} W/m^2 (NaN if t-20min not observed)",
        "interpretation": {R_RATIO_HIGH: "suspected pyranometer/module transient mismatch "
                                         "(fast-changing cloud when ramp is large)",
                           R_RATIO_LOW: "suspected fault, soiling or shading"},
    })
    log.info("Step 5: ratio_high=%d ratio_low=%d (%.2f%% of rows)", n_high, n_low, 100 * frac)
    if policy == "abort" and frac > CFG.ABORT_FLAGGED_FRACTION:
        raise CleaningAbort(f"ratio rule flagged {frac:.2%} > {CFG.ABORT_FLAGGED_FRACTION:.0%}; "
                            "rule too aggressive — stopping")


def _step_temp_inversion(df: pd.DataFrame, report: CleaningReport, hours: dict) -> None:
    """Step 6: flag module_temp < ambient_temp only at midday; early-morning cases are legitimate."""
    if not {MODULE_TEMP, AMBIENT_TEMP} <= set(df.columns):
        report.flagged_counts[R_TEMP_INVERSION] = 0
        report.notes.append({"rule": R_TEMP_INVERSION, "skipped": "needs both module and ambient temperature"})
        return
    inv = df[MODULE_TEMP] < df[AMBIENT_TEMP]
    hour = df[CFG.TIME_COL].dt.hour
    legit = inv & hour.isin(hours["legit"])
    midday = inv & hour.isin(hours["midday"])
    other = inv & ~legit & ~midday
    n = _add_flag(df, midday, R_TEMP_INVERSION)
    report.flagged_counts[R_TEMP_INVERSION] = n
    report.notes.append({
        "rule": R_TEMP_INVERSION, "total_inversions": int(inv.sum()),
        "legitimate_hours": list(hours["legit"]), "legitimate_not_flagged": int(legit.sum()),
        "flagged_hours": list(hours["midday"]), "flagged": n,
        "other_hours_not_flagged": int(other.sum()),
        "why_morning_is_legitimate": "overnight radiative cooling leaves the module below ambient; "
                                     "thermal lag means it has not yet warmed after sunrise",
    })
    log.info("Step 6: inversions total=%d, legit(after sunrise)=%d, flagged midday=%d",
             int(inv.sum()), int(legit.sum()), n)


def _step_stuck_sensor(df: pd.DataFrame, report: CleaningReport, sampling_minutes: float) -> None:
    """Step 7: flag rows where >= N environmental channels repeat the previous sample exactly."""
    cols = [c for c in CFG.STUCK_SENSOR_COLUMNS if c in df.columns]
    min_cols = min(CFG.STUCK_SENSOR_MIN_COLUMNS, len(cols))
    if min_cols < 2:
        report.flagged_counts[R_STUCK] = 0
        report.notes.append({"rule": R_STUCK, "skipped": "needs at least two environmental channels"})
        return
    same = pd.DataFrame({c: df[c] == value_at_offset(df, c, sampling_minutes, CFG.TIME_COL)
                         for c in cols})
    n_same = same.sum(axis=1)
    mask = n_same >= min_cols
    n = _add_flag(df, mask, R_STUCK)
    report.flagged_counts[R_STUCK] = n
    pmax_repeats = int((df[CFG.TARGET] == value_at_offset(df, CFG.TARGET, sampling_minutes,
                                                          CFG.TIME_COL)).sum())
    report.notes.append({
        "rule": R_STUCK, "columns": cols,
        "min_simultaneous": min_cols, "flagged": n,
        "single_column_repeats": {c: int(same[c].sum()) for c in same},
        "pmax_adjacent_repeats_not_flagged": pmax_repeats,
        "why_pmax_repeats_ignored": "power is often integer-quantised; equal adjacent values are expected",
    })
    log.info("Step 7: stuck-sensor rows=%d (power repeats ignored: %d)", n, pmax_repeats)


def _step_quantization_note(df: pd.DataFrame, report: CleaningReport, quantum_w: Optional[float]) -> None:
    """Step 8: record power quantisation and its irreducible error floor."""
    p = df[CFG.TARGET].dropna()
    q = quantum_w if quantum_w else 0.0
    report.notes.append({
        "rule": "quantization", "pmax_all_integer": bool((p == p.round()).all()),
        "n_unique_pmax": int(p.nunique()), "quantum_w": q,
        "irreducible_mae_floor_w": q / 4, "irreducible_rmse_floor_w": round(q / np.sqrt(12), 4),
        "note": "uniform rounding error on [-q/2, q/2]; not an error, context for metrics",
    })


# --------------------------------------------------------------------------- entry point
def cleaning_limits(rated_capacity_w: Optional[float], *, sampling_minutes: float, inversion_hours: dict,
                    power_quantum_w: Optional[float] = None, rule_version: str = "auto-1",
                    flag_rate_policy: str = "assess") -> dict:
    """Limits for an arbitrary dataset from PHYSICS (src.physics) and its own capacity. No other dataset's constants.

    Power can be no higher than the capacity at PR_MAX under the largest irradiance any surface receives
    (Sa at perihelion + the POA allowance); the power/irradiance hard cap is PR_MAX x capacity / G_STC. Without a
    capacity (capacity ladder rung 4) both are open and the PR checks record could-not-run.
    """
    from src import physics as PH
    sa_max = 1412.0                      # extraterrestrial normal irradiance at perihelion (Sa, early January)
    if rated_capacity_w:
        hi = float(rated_capacity_w) * PH.PR_MAX * (sa_max + PH.POA_ALLOWANCE_W) / PH.G_STC_W_M2
        hard = PH.PR_MAX * float(rated_capacity_w) / PH.G_STC_W_M2
    else:
        hi, hard = None, None
    return {"rule_version": rule_version, "rated_capacity_w": rated_capacity_w, "power_bounds": (0.0, hi),
            "ratio_hard_max": hard, "bounds": PH.bounds(), "sampling_minutes": float(sampling_minutes),
            "inversion_hours": inversion_hours, "power_quantum_w": power_quantum_w,
            "flag_rate_policy": flag_rate_policy, "ratio_min_irradiance": PH.COMPARISON_MIN_W}


def frozen_limits(site_id: str) -> dict:
    """The limits a site's FROZEN rule version was run with, read from that site's own fitted store."""
    from src.fitted import load
    lim = dict(load(site_id).get("cleaning_limits"))
    lim["power_bounds"] = tuple(lim["power_bounds"])
    lim["bounds"] = {k: tuple(v) for k, v in lim["bounds"].items()}
    return lim


def frozen_clean(df: pd.DataFrame, mapping: ColumnMapping | None, site_id: str) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean ``df`` with ``site_id``'s frozen rule version: its stored limits plus the location-free standards checks."""
    from src.fitted import load
    from src.qc import location_free_flags
    kind = load(site_id).get("irradiance_kind")
    return clean(df, mapping, {**frozen_limits(site_id), "extra_flags": location_free_flags(df, kind)})


def _leakage_for(df: pd.DataFrame, mapping: ColumnMapping | None) -> dict:
    """Detected leakage keyed by the column's name IN ``df`` (canonical or auxiliary), minus overrides."""
    if mapping is not None and mapping.leakage:
        inv = {src: canon for canon, src in mapping.columns.items()}
        return {inv.get(c, c): v for c, v in mapping.leakage.items() if c not in mapping.leakage_overrides}
    from src.leakage import detect_leakage
    return detect_leakage(df, CFG.TARGET)


def clean(df: pd.DataFrame, mapping: ColumnMapping | None = None,
          limits: dict | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the Section 9 cleaning rules in order to a CANONICAL frame.

    ``mapping`` supplies the detected leakage columns (``mapping.leakage``); without one, leakage
    is detected here. ``limits`` = :func:`cleaning_limits` (default: the 2010 module).

    Returns:
        ``(clean_df, report)``: every input row retained with ``quality_flag``
        and ``is_trainable`` columns, plus the auditable ``CleaningReport``.

    Raises:
        CleaningAbort: if the ratio rule or the total flags exceed
        ``ABORT_FLAGGED_FRACTION`` of rows (above ``MAX_FLAGGED_FRACTION`` the report only warns).
    """
    from src.cleaning.provenance import assert_no_predicted
    assert_no_predicted(df, "cleaning statistics")             # the ratio reference is fitted on these rows
    if limits is None:
        raise ValueError("clean() needs THIS dataset's limits (src.cleaning.record.cleaning_limits for an upload, "
                         "frozen_limits(site_id) for a frozen rule version): there is no default dataset")
    missing = [k for k in LIMIT_KEYS if k not in limits]
    if missing:
        raise ValueError(f"cleaning limits are missing {missing}")
    policy = limits["flag_rate_policy"]
    report = CleaningReport(rows_in=len(df), rows_out=0, rows_trainable=0)
    report.schema_errors = V.check_schema(df)
    if report.schema_errors:
        raise ValueError(f"schema errors: {report.schema_errors}")
    leakage = _leakage_for(df, mapping)
    report.gaps = V.detect_gaps(df)
    report.monthly_coverage = V.monthly_coverage(df)
    domain = V.check_domain(df)
    report.notes.append({"rule": "physical_vs_derived_domain",
                         "physical_bounds": "constants (CFG.*_BOUNDS): what CAN occur; violations are flagged and "
                                            "drive PHYSICALLY_INCONSISTENT",
                         "derived_domain": "data: what the model has SEEN (min/max of trainable rows, see "
                                           "'validity_domain'); irradiance below it is outside the domain"})
    report.notes.append({"rule": "coverage", **V.coverage_details(df)})
    prefiltered = domain.details["night_rows"]["n_rows"] == 0
    report.notes.append({
        "rule": "gaps",
        "n_intraday": sum(g["kind"] == "intraday" for g in report.gaps),
        "n_missing_day_runs": sum(g["kind"] == "missing_days" for g in report.gaps),
        "missing_days_total": int(sum(int(g["duration"].split()[0])
                                      for g in report.gaps if g["kind"] == "missing_days")),
        "intraday_definition": f"consecutive diff > {CFG.INTRADAY_GAP_MINUTES} min within one calendar day",
        "caveat": ("intraday gaps are absent timestamps; because the file holds no low-irradiance rows (it "
                   f"starts at {domain.details['irradiance_min']:.4g} W/m^2), a gap may be a sub-threshold "
                   "irradiance dip rather than a logger outage — the data cannot distinguish the two")
                  if prefiltered else "intraday gaps are absent timestamps (logger outages)",
        "consequence": "lag features must be built by timestamp lookup and never span a gap",
    })

    df = df.copy()
    df = _step_drop_columns(df, report, leakage)
    df = _step_duplicates(df, report)
    df[FLAG_COL] = ""
    suppress = set(limits.get("suppress", ()))
    _step_null_target(df, report, leakage)
    night = limits.get("night")
    if night is not None:                          # outside this dataset's daylight window: kept, excluded, reasoned
        report.flagged_counts["night"] = _add_flag(df, night.reindex(df.index).fillna(False), "night")
    bounds = {**limits["bounds"], CFG.TARGET: tuple(limits["power_bounds"])}
    _step_bounds(df, report, bounds, policy)
    for rule, mask in (limits.get("extra_flags") or {}).items():
        if rule in suppress:
            report.flagged_counts[f"{rule} (suppressed)"] = int(mask.reindex(df.index).fillna(False).sum())
            continue
        report.flagged_counts[rule] = _add_flag(df, mask.reindex(df.index).fillna(False), rule)
    if extra := limits.get("extra_flags"):
        report.notes.append({"rule": "standards_checks", "rules": sorted(extra), "suppressed": sorted(suppress),
                             "source": "src.qc (QCRad via pvanalytics; POA and PR bounds from src.physics)"})
    if not ({R_RATIO_HIGH, R_RATIO_LOW} <= suppress):
        _step_ratio(df, report, limits["ratio_hard_max"], limits["sampling_minutes"], policy,
                    limits.get("ratio_min_irradiance"))
        for r in suppress & {R_RATIO_HIGH, R_RATIO_LOW}:   # one side suppressed: undo just that flag
            df[FLAG_COL] = df[FLAG_COL].str.replace(rf"(^|\|){r}(?=$|\|)", "", regex=True).str.strip("|")
            report.flagged_counts[f"{r} (suppressed)"] = report.flagged_counts.pop(r, 0)
    else:
        report.notes.append({"rule": "ratio_anomaly", "suppressed": True, "why": "ASSESS: miscalibrated for this dataset"})
    if R_TEMP_INVERSION in suppress:
        report.notes.append({"rule": R_TEMP_INVERSION, "suppressed": True})
    else:
        _step_temp_inversion(df, report, limits["inversion_hours"])
    if R_STUCK in suppress:
        report.notes.append({"rule": R_STUCK, "suppressed": True})
    else:
        _step_stuck_sensor(df, report, limits["sampling_minutes"])
    _step_quantization_note(df, report, limits["power_quantum_w"])

    df[TRAINABLE_COL] = df[FLAG_COL] == ""
    report.rows_out = len(df)
    report.rows_trainable = int(df[TRAINABLE_COL].sum())
    n_flagged = report.rows_out - report.rows_trainable
    report.flagged_counts["any_flag_total"] = n_flagged
    frac = n_flagged / report.rows_out
    report.notes.append({"rule": "validity_domain",
                         "derived_domain": V.derived_domain(df.loc[df[TRAINABLE_COL]]),
                         "night_rows": domain.details["night_rows"], "message": domain.message,
                         "definition": "min/max of every environmental feature over trainable rows: what the "
                                       "model has seen. Irradiance below the minimum is outside the domain."})
    report.notes.append({"rule": "summary", "rows_flagged": n_flagged,
                         "fraction_flagged": round(frac, 5),
                         "warn_above_fraction": CFG.MAX_FLAGGED_FRACTION,
                         "abort_above_fraction": CFG.ABORT_FLAGGED_FRACTION,
                         "limits": {k: (list(v) if isinstance(v, tuple) else v) for k, v in limits.items()
                                    if k not in ("extra_flags", "night")}})
    log.info("Clean: rows in=%d out=%d trainable=%d flagged=%d (%.2f%%)",
             report.rows_in, report.rows_out, report.rows_trainable, n_flagged, 100 * frac)
    if policy == "abort" and frac > CFG.ABORT_FLAGGED_FRACTION:
        raise CleaningAbort(f"total flagged {frac:.2%} exceeds {CFG.ABORT_FLAGGED_FRACTION:.0%}: a rule or the "
                            "column mapping is probably wrong (check units and capacity)")
    if policy == "abort" and frac > CFG.MAX_FLAGGED_FRACTION:
        msg = (f"{frac:.2%} of rows flagged (above the {CFG.MAX_FLAGGED_FRACTION:.0%} review threshold, below the "
               f"{CFG.ABORT_FLAGGED_FRACTION:.0%} abort threshold). Typical for short histories; review the flags.")
        report.notes.append({"rule": "flag_rate_warning", "fraction_flagged": round(frac, 5), "message": msg})
        log.warning(msg)
    return df, report


def derived_domain_from_report(report: Any) -> dict:
    """The derived validity domain recorded by :func:`clean` (``{}`` if absent)."""
    notes = report.notes if hasattr(report, "notes") else report.get("notes", [])
    return next((n["derived_domain"] for n in notes
                 if isinstance(n, dict) and n.get("rule") == "validity_domain" and "derived_domain" in n), {})


def save_clean(df: pd.DataFrame, report: CleaningReport, mapping: ColumnMapping | None = None) -> None:
    """Persist the clean dataset (parquet, in the dataset's OWN column names), its mapping and report."""
    from src.ingest import bundled_mapping
    mapping = mapping or bundled_mapping()
    save_parquet(mapping.rename_to_source(df), CFG.CLEAN_PARQUET)
    save_json(report, CFG.CLEANING_REPORT_JSON)
    mapping.save(CFG.CLEAN_MAPPING_JSON)
    log.info("Saved %s, %s and %s", CFG.CLEAN_PARQUET, CFG.CLEANING_REPORT_JSON, CFG.CLEAN_MAPPING_JSON)


def clean_mapping() -> ColumnMapping:
    """The mapping persisted beside the clean dataset (the bundled mapping if none was saved)."""
    from src.ingest import bundled_mapping
    return ColumnMapping.load(CFG.CLEAN_MAPPING_JSON) if CFG.CLEAN_MAPPING_JSON.exists() else bundled_mapping()


def load_clean() -> pd.DataFrame:
    """Load the cached clean dataset in CANONICAL column names, every row tagged MEASURED (on-site instruments).

    The tag is attached on read: the persisted file is unchanged (the equivalence test hashes it)."""
    from src.cleaning.provenance import Provenance, tag
    return tag(clean_mapping().rename_to_canonical(pd.read_parquet(CFG.CLEAN_PARQUET)), Provenance.MEASURED)
