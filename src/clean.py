"""Section 9 — flag, never delete.

``clean(df)`` keeps every input row, drops only constant/redundant columns,
and adds ``quality_flag`` (``"|"``-joined rule names, empty when clean) and
``is_trainable``. Every exclusion is attributable to a named rule recorded in
the ``CleaningReport``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import CFG, LEAKAGE_COLUMNS
from src.contracts import CleaningReport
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


class CleaningAbort(RuntimeError):
    """Raised when a cleaning rule is too aggressive (flags > MAX_FLAGGED_FRACTION)."""


# --------------------------------------------------------------------------- helpers
def _add_flag(df: pd.DataFrame, mask: pd.Series, rule: str) -> int:
    """Append ``rule`` to ``quality_flag`` where ``mask`` is True. Returns rows hit."""
    mask = mask.fillna(False).astype(bool)
    cur = df.loc[mask, FLAG_COL]
    df.loc[mask, FLAG_COL] = np.where(cur == "", rule, cur + "|" + rule)
    return int(mask.sum())


def ratio_reference(temp: pd.Series, ratio: pd.Series) -> pd.DataFrame:
    """Binned-median reference of ``ratio = Pmax/Gt`` versus module temperature.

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
def _step_drop_columns(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Step 1 (RULE 2): drop constant and redundant columns, after verifying they are."""
    evidence: dict[str, Any] = {}
    for col in ("module", "ModuleYear"):
        evidence[col] = {"n_unique": int(df[col].nunique()),
                         "value": str(df[col].iloc[0])}
    evidence["ModuleMonth"] = {
        "equals_time_month": bool((df["ModuleMonth"] == df[CFG.TIME_COL].dt.month).all())}
    df = df.drop(columns=list(CFG.DROP_COLUMNS))
    report.columns_dropped = list(CFG.DROP_COLUMNS)
    report.notes.append({"rule": "drop_columns", "reason": "constant or reproducible from time",
                         "evidence": evidence,
                         "consequence": "no module-degradation analysis is possible (single module, single year)"})
    report.notes.append({"rule": "leakage_columns_retained_in_file",
                         "columns": sorted(LEAKAGE_COLUMNS),
                         "reason": "kept for audit only (same I-V sweep as Pmax); never used as model features"})
    log.info("Step 1: dropped %s", list(CFG.DROP_COLUMNS))
    return df


def _step_duplicates(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Step 2: remove exact duplicate rows (expected 0)."""
    n_dup = int(df.duplicated().sum())
    if n_dup:
        df = df.drop_duplicates().reset_index(drop=True)
    report.duplicate_rows_removed = n_dup
    log.info("Step 2: exact duplicate rows = %d", n_dup)
    return df


def _step_null_target(df: pd.DataFrame, report: CleaningReport) -> None:
    """Step 3 (RULE 6): flag null-target rows. No imputation, no deletion."""
    null = df[CFG.TARGET].isna()
    elec = sorted(LEAKAGE_COLUMNS | {CFG.TARGET})
    simultaneous = bool((df.loc[null, elec].isna().all(axis=1)).all())
    n = _add_flag(df, null, R_NULL_TARGET)
    report.null_target_rows = n
    report.flagged_counts[R_NULL_TARGET] = n
    days = sorted({d.isoformat() for d in df.loc[null, CFG.TIME_COL].dt.date})
    runs = (null != null.shift()).cumsum()[null]
    run_lengths = runs.value_counts().sort_index().tolist()
    report.notes.append({"rule": R_NULL_TARGET, "count": n,
                         "all_electrical_null_simultaneously": simultaneous,
                         "environmental_complete_on_these_rows":
                             bool(df.loc[null, list(CFG.FEATURE_POOL)].notna().all().all()),
                         "distinct_days": days, "n_runs": len(run_lengths),
                         "run_lengths_rows": run_lengths,
                         "action": "flagged, excluded from training; Pmax NOT imputed; row retained",
                         "interpretation": "instrument outage (I-V tracer), not random missingness"})
    log.info("Step 3: null target rows = %d across %d days", n, len(days))


def _step_bounds(df: pd.DataFrame, report: CleaningReport) -> None:
    """Step 4: flag physical-plausibility violations per column."""
    for col, (lo, hi) in CFG.bounds_by_column().items():
        mask = (df[col] < lo) | (df[col] > hi)
        rule = R_BOUND.format(col=col)
        report.flagged_counts[rule] = _add_flag(df, mask, rule)
    report.notes.append({"rule": "bound_violation", "bounds": CFG.bounds_by_column()})
    log.info("Step 4: bound violations %s",
             {k: v for k, v in report.flagged_counts.items() if k.startswith("bound")})


def _step_ratio(df: pd.DataFrame, report: CleaningReport) -> None:
    """Step 5: temperature-conditioned Pmax/Gt anomaly flag (MAD-based)."""
    ratio = df[CFG.TARGET] / df["Gt"]
    eligible = (df[FLAG_COL] == "") & ratio.notna()
    ref = ratio_reference(df.loc[eligible, "Temp_Mid_avg"], ratio[eligible])
    exp = expected_ratio(df["Temp_Mid_avg"], ref)
    resid = ratio - exp
    mad = float(np.median(np.abs(resid[eligible] - np.median(resid[eligible]))))
    robust_sigma = 1.4826 * mad
    z = resid / robust_sigma

    df["ratio"] = ratio
    df["ratio_expected"] = exp
    df["ratio_robust_z"] = z
    df["gt_ramp_2step"] = (df["Gt"] - value_at_offset(
        df, "Gt", CFG.RAMP_LOOKBACK_STEPS * CFG.SAMPLING_MINUTES)).abs()

    outlier = ratio.notna() & ((z.abs() > CFG.RATIO_MAD_THRESHOLD) | (ratio > CFG.RATIO_HARD_MAX))
    high = outlier & ((resid > 0) | (ratio > CFG.RATIO_HARD_MAX))
    low = outlier & ~high
    n_high = _add_flag(df, high, R_RATIO_HIGH)
    n_low = _add_flag(df, low, R_RATIO_LOW)
    report.flagged_counts[R_RATIO_HIGH] = n_high
    report.flagged_counts[R_RATIO_LOW] = n_low

    ramp = df["gt_ramp_2step"] > CFG.RAMP_DGT_THRESHOLD
    frac = (n_high + n_low) / len(df)
    report.notes.append({
        "rule": "ratio_anomaly",
        "definition": "ratio = Pmax/Gt; expectation = linear interp of binned medians vs Temp_Mid_avg; "
                      "z = (ratio - expectation) / (1.4826 * MAD); flag |z| > threshold OR ratio > hard max",
        "reference_knots": ref.round(5).to_dict(orient="records"),
        "mad": round(mad, 6), "robust_sigma": round(robust_sigma, 6),
        "z_threshold": CFG.RATIO_MAD_THRESHOLD, "hard_max": CFG.RATIO_HARD_MAX,
        "n_ratio_above_hard_max": int((ratio > CFG.RATIO_HARD_MAX).sum()),
        "ratio_high": n_high, "ratio_low": n_low, "fraction_of_rows": round(frac, 5),
        "ratio_high_with_gt_ramp": int((high & ramp).sum()),
        "ratio_low_with_gt_ramp": int((low & ramp).sum()),
        "ramp_definition": f"|Gt(t) - Gt(t-{CFG.RAMP_LOOKBACK_STEPS * CFG.SAMPLING_MINUTES}min)| "
                           f"> {CFG.RAMP_DGT_THRESHOLD} W/m^2 (NaN if t-20min not observed)",
        "interpretation": {R_RATIO_HIGH: "suspected pyranometer/module transient mismatch "
                                         "(fast-changing cloud when ramp is large)",
                           R_RATIO_LOW: "suspected fault, soiling or shading"},
    })
    log.info("Step 5: ratio_high=%d ratio_low=%d (%.2f%% of rows)", n_high, n_low, 100 * frac)
    if frac > CFG.MAX_FLAGGED_FRACTION:
        raise CleaningAbort(f"ratio rule flagged {frac:.2%} > {CFG.MAX_FLAGGED_FRACTION:.0%}; "
                            "rule too aggressive — stopping")


def _step_temp_inversion(df: pd.DataFrame, report: CleaningReport) -> None:
    """Step 6: flag Temp_Mid_avg < Tamb only at midday; early-morning cases are legitimate."""
    inv = df["Temp_Mid_avg"] < df["Tamb"]
    hour = df[CFG.TIME_COL].dt.hour
    legit = inv & hour.isin(CFG.INVERSION_LEGIT_HOURS)
    midday = inv & hour.isin(CFG.INVERSION_MIDDAY_HOURS)
    other = inv & ~legit & ~midday
    n = _add_flag(df, midday, R_TEMP_INVERSION)
    report.flagged_counts[R_TEMP_INVERSION] = n
    report.notes.append({
        "rule": R_TEMP_INVERSION, "total_inversions": int(inv.sum()),
        "legitimate_hours": list(CFG.INVERSION_LEGIT_HOURS), "legitimate_not_flagged": int(legit.sum()),
        "flagged_hours": list(CFG.INVERSION_MIDDAY_HOURS), "flagged": n,
        "other_hours_not_flagged": int(other.sum()),
        "why_morning_is_legitimate": "overnight radiative cooling leaves the module below ambient; "
                                     "thermal lag means it has not yet warmed after sunrise",
    })
    log.info("Step 6: inversions total=%d, legit(06-08)=%d, flagged midday=%d",
             int(inv.sum()), int(legit.sum()), n)


def _step_stuck_sensor(df: pd.DataFrame, report: CleaningReport) -> None:
    """Step 7: flag rows where >= N environmental channels repeat the previous sample exactly."""
    same = pd.DataFrame({c: df[c] == value_at_offset(df, c, CFG.SAMPLING_MINUTES)
                         for c in CFG.STUCK_SENSOR_COLUMNS})
    n_same = same.sum(axis=1)
    mask = n_same >= CFG.STUCK_SENSOR_MIN_COLUMNS
    n = _add_flag(df, mask, R_STUCK)
    report.flagged_counts[R_STUCK] = n
    pmax_repeats = int((df[CFG.TARGET] == value_at_offset(df, CFG.TARGET, CFG.SAMPLING_MINUTES)).sum())
    report.notes.append({
        "rule": R_STUCK, "columns": list(CFG.STUCK_SENSOR_COLUMNS),
        "min_simultaneous": CFG.STUCK_SENSOR_MIN_COLUMNS, "flagged": n,
        "single_column_repeats": {c: int(same[c].sum()) for c in same},
        "pmax_adjacent_repeats_not_flagged": pmax_repeats,
        "why_pmax_repeats_ignored": "Pmax is integer-quantised; equal adjacent values are expected",
    })
    log.info("Step 7: stuck-sensor rows=%d (Pmax repeats ignored: %d)", n, pmax_repeats)


def _step_quantization_note(df: pd.DataFrame, report: CleaningReport) -> None:
    """Step 8: record Pmax integer quantisation and its irreducible error floor."""
    p = df[CFG.TARGET].dropna()
    q = CFG.PMAX_QUANTUM_W
    report.notes.append({
        "rule": "quantization", "pmax_all_integer": bool((p == p.round()).all()),
        "n_unique_pmax": int(p.nunique()), "quantum_w": q,
        "irreducible_mae_floor_w": q / 4, "irreducible_rmse_floor_w": round(q / np.sqrt(12), 4),
        "note": "uniform rounding error on [-q/2, q/2]; not an error, context for metrics",
    })


# --------------------------------------------------------------------------- entry point
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the Section 9 cleaning rules in order.

    Returns:
        ``(clean_df, report)``: every input row retained with ``quality_flag``
        and ``is_trainable`` columns, plus the auditable ``CleaningReport``.

    Raises:
        CleaningAbort: if the ratio rule or the total flags exceed
        ``MAX_FLAGGED_FRACTION`` of rows.
    """
    report = CleaningReport(rows_in=len(df), rows_out=0, rows_trainable=0)
    report.schema_errors = V.check_schema(df)
    if report.schema_errors:
        raise ValueError(f"schema errors: {report.schema_errors}")
    report.gaps = V.detect_gaps(df)
    report.monthly_coverage = V.monthly_coverage(df)
    domain = V.check_domain(df)
    report.notes.append({"rule": "validity_domain", "gt_domain_min": CFG.GT_DOMAIN_MIN,
                         **domain.details, "message": domain.message})
    report.notes.append({"rule": "coverage", **V.coverage_details(df)})
    report.notes.append({
        "rule": "gaps",
        "n_intraday": sum(g["kind"] == "intraday" for g in report.gaps),
        "n_missing_day_runs": sum(g["kind"] == "missing_days" for g in report.gaps),
        "missing_days_total": int(sum(int(g["duration"].split()[0])
                                      for g in report.gaps if g["kind"] == "missing_days")),
        "intraday_definition": f"consecutive diff > {CFG.INTRADAY_GAP_MINUTES} min within one calendar day",
        "caveat": "intraday gaps are absent timestamps; because the file is pre-filtered at "
                  "Gt >= 100 W/m^2, a gap may be a sub-threshold irradiance dip rather than a "
                  "logger outage — the data cannot distinguish the two",
        "consequence": "lag features must be built by timestamp lookup and never span a gap",
    })

    df = df.copy()
    df = _step_drop_columns(df, report)
    df = _step_duplicates(df, report)
    df[FLAG_COL] = ""
    _step_null_target(df, report)
    _step_bounds(df, report)
    _step_ratio(df, report)
    _step_temp_inversion(df, report)
    _step_stuck_sensor(df, report)
    _step_quantization_note(df, report)

    df[TRAINABLE_COL] = df[FLAG_COL] == ""
    report.rows_out = len(df)
    report.rows_trainable = int(df[TRAINABLE_COL].sum())
    n_flagged = report.rows_out - report.rows_trainable
    report.flagged_counts["any_flag_total"] = n_flagged
    frac = n_flagged / report.rows_out
    report.notes.append({"rule": "summary", "rows_flagged": n_flagged,
                         "fraction_flagged": round(frac, 5),
                         "max_allowed_fraction": CFG.MAX_FLAGGED_FRACTION})
    log.info("Clean: rows in=%d out=%d trainable=%d flagged=%d (%.2f%%)",
             report.rows_in, report.rows_out, report.rows_trainable, n_flagged, 100 * frac)
    if frac > CFG.MAX_FLAGGED_FRACTION:
        raise CleaningAbort(f"total flagged {frac:.2%} exceeds {CFG.MAX_FLAGGED_FRACTION:.0%}")
    return df, report


def save_clean(df: pd.DataFrame, report: CleaningReport) -> None:
    """Persist the clean dataset (parquet) and cleaning report (JSON)."""
    save_parquet(df, CFG.CLEAN_PARQUET)
    save_json(report, CFG.CLEANING_REPORT_JSON)
    log.info("Saved %s and %s", CFG.CLEAN_PARQUET, CFG.CLEANING_REPORT_JSON)


def load_clean() -> pd.DataFrame:
    """Load the cached clean dataset."""
    return pd.read_parquet(CFG.CLEAN_PARQUET)
