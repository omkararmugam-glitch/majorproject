"""Section 8 — read-only validation. Returns findings; never mutates the data."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class Finding:
    """One validation result. ``severity`` is "info", "warning" or "error"."""
    check: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def check_schema(df: pd.DataFrame) -> list[str]:
    """Check a CANONICAL frame: required columns present, timestamp is datetime, canonical
    numeric columns are numeric. Auxiliary columns are not checked (they are audit-only).

    Returns:
        A list of human-readable schema errors (empty when the schema is usable).
    """
    from src.schema import CANONICAL, REQUIRED, TIMESTAMP
    errors: list[str] = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
    if TIMESTAMP in df.columns and not pd.api.types.is_datetime64_any_dtype(df[TIMESTAMP]):
        errors.append(f"dtype mismatch on {TIMESTAMP}: expected datetime64, got {df[TIMESTAMP].dtype}")
    for col in CANONICAL:
        if col == TIMESTAMP or col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            errors.append(f"dtype mismatch on {col}: expected numeric, got {df[col].dtype}")
    return errors


def timestamp_diffs(df: pd.DataFrame) -> pd.Series:
    """Return consecutive time differences in minutes (first element NaN)."""
    return df[CFG.TIME_COL].diff().dt.total_seconds() / 60.0


def check_timestamps(df: pd.DataFrame) -> dict[str, Any]:
    """Check monotonicity / uniqueness and summarise the consecutive-diff distribution.

    Returns:
        Dict with ``monotonic``, ``n_duplicates`` and ``diff_counts`` (top diffs, minutes).
    """
    t = df[CFG.TIME_COL]
    diffs = timestamp_diffs(df).dropna()
    return {
        "monotonic": bool(t.is_monotonic_increasing),
        "n_duplicates": int(t.duplicated().sum()),
        "diff_counts_minutes": {float(k): int(v) for k, v in diffs.value_counts().head(10).items()},
        "dominant_diff_minutes": float(diffs.mode().iloc[0]),
    }


def detect_gaps(df: pd.DataFrame, *, cadence_minutes: float = 0) -> list[dict[str, Any]]:
    """Detect intra-day gaps above both the configured threshold and sample cadence
    and day-level gaps (runs of missing calendar dates).

    Returns:
        List of dicts ``{kind, start, end, duration}`` ordered by start time.
        ``start``/``end`` are the last/first observed timestamps around an
        intra-day gap, or the first/last missing date of a day-level gap.
    """
    t = df[CFG.TIME_COL]
    gaps: list[dict[str, Any]] = []

    same_day = t.dt.date == t.shift().dt.date
    diffs = timestamp_diffs(df)
    mask = same_day & (diffs > max(CFG.INTRADAY_GAP_MINUTES, cadence_minutes))
    for i in np.flatnonzero(mask.to_numpy()):          # positional (works for any index labels)
        prev, cur = t.iloc[i - 1], t.iloc[i]
        gaps.append({"kind": "intraday", "start": prev.isoformat(), "end": cur.isoformat(),
                     "duration": f"{int(diffs.iloc[i])} min"})

    observed = pd.DatetimeIndex(t.dt.normalize().unique())
    full = pd.date_range(observed.min(), observed.max(), freq="D")
    missing = full.difference(observed)
    if len(missing):
        run_id = (pd.Series(missing).diff() != pd.Timedelta(days=1)).cumsum()
        for _, run in pd.Series(missing).groupby(run_id.values):
            gaps.append({"kind": "missing_days", "start": run.iloc[0].date().isoformat(),
                         "end": run.iloc[-1].date().isoformat(),
                         "duration": f"{len(run)} days"})
    gaps.sort(key=lambda g: g["start"])
    return gaps


def check_bounds(df: pd.DataFrame, bounds: dict | None = None) -> dict[str, int]:
    """Count physical-plausibility violations per column present (NaNs are not violations).

    Returns:
        ``{column: n_violations}`` for every bounded column present in ``df``.
    """
    out: dict[str, int] = {}
    from src import physics as PH
    for col, (lo, hi) in (bounds or {**PH.bounds(), "irradiance": PH.irradiance_bounds(None)}).items():
        if col not in df.columns:
            continue
        s = df[col]
        out[col] = int(((s < lo) | (s > hi)).sum())
    return out


def monthly_coverage(df: pd.DataFrame) -> dict[int, int]:
    """Return ``{month: distinct calendar days observed}``."""
    t = df[CFG.TIME_COL]
    return {int(m): int(n) for m, n in t.dt.date.groupby(t.dt.month).nunique().items()}


def coverage_details(df: pd.DataFrame) -> dict[str, Any]:
    """Rows per day (min/median/max) and earliest/latest observation time per month."""
    t = df[CFG.TIME_COL]
    per_day = t.groupby(t.dt.date).size()
    tod = t.dt.strftime("%H:%M")
    by_month = tod.groupby(t.dt.month).agg(["min", "max"])
    return {
        "rows_per_day": {"min": int(per_day.min()), "median": float(per_day.median()),
                         "max": int(per_day.max())},
        "n_days": int(per_day.size),
        "time_of_day_by_month": {int(m): {"earliest": r["min"], "latest": r["max"]}
                                 for m, r in by_month.iterrows()},
    }


def derived_domain(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """What the data has SEEN: min/max of every environmental feature present (data, not physics).

    Physical bounds (``src.physics``) say what CAN occur; this says what a model trained
    on ``df`` has observed. Irradiance below the derived minimum is outside the validity domain.
    """
    from src.schema import ENV_COLUMNS
    out = {}
    for c in ENV_COLUMNS:
        if c in df.columns and df[c].notna().any():
            out[c] = {"min": float(df[c].min()), "max": float(df[c].max())}
    return out


def night_rows(df: pd.DataFrame) -> dict[str, Any]:
    """Share of rows at night / near-zero irradiance (they inflate R^2 when present)."""
    from src.schema import IRRADIANCE
    n = int((df[IRRADIANCE] < CFG.NIGHT_IRRADIANCE_W).sum())
    return {"threshold_w_m2": CFG.NIGHT_IRRADIANCE_W, "n_rows": n, "share": n / max(len(df), 1)}


def check_domain(df: pd.DataFrame) -> Finding:
    """Report the derived irradiance domain and warn loudly about night / near-zero rows."""
    from src.schema import IRRADIANCE
    dom = derived_domain(df).get(IRRADIANCE, {})
    night = night_rows(df)
    details = {"irradiance_min": dom.get("min"), "irradiance_max": dom.get("max"), "night_rows": night}
    if night["n_rows"]:
        msg = (f"!!! {night['n_rows']} rows ({night['share']:.1%}) have irradiance < {CFG.NIGHT_IRRADIANCE_W:g} W/m² "
               "(night / near-zero output). Near-zero-power rows are trivially easy to predict and INFLATE R²; "
               "report daylight-only metrics as well.")
        log.warning(msg)
        return Finding("domain", "warning", msg, details)
    msg = (f"irradiance.min() = {dom.get('min', float('nan')):.4f}: no night rows; the derived validity domain "
           "starts at the lowest irradiance observed")
    log.info(msg)
    return Finding("domain", "info", msg, details)


def validate(df: pd.DataFrame) -> list[Finding]:
    """Run every Section 8 check and return the findings. Does not mutate ``df``."""
    findings: list[Finding] = []

    schema_errors = check_schema(df)
    findings.append(Finding("schema", "error" if schema_errors else "info",
                            "schema mismatch" if schema_errors else "schema OK",
                            {"errors": schema_errors}))

    ts = check_timestamps(df)
    ok = ts["monotonic"] and ts["n_duplicates"] == 0
    findings.append(Finding("timestamps", "info" if ok else "error",
                            f"dominant sampling {ts['dominant_diff_minutes']} min", ts))

    gaps = detect_gaps(df)
    findings.append(Finding("gaps", "warning" if gaps else "info",
                            f"{sum(g['kind'] == 'intraday' for g in gaps)} intra-day gaps, "
                            f"{sum(g['kind'] == 'missing_days' for g in gaps)} missing-day runs",
                            {"gaps": gaps}))

    bounds = check_bounds(df)
    findings.append(Finding("physical_bounds", "warning" if any(bounds.values()) else "info",
                            "bound violations by column", bounds))

    cov = {"days_per_month": monthly_coverage(df), **coverage_details(df)}
    findings.append(Finding("coverage", "info", "coverage summary", cov))

    findings.append(check_domain(df))

    for f in findings:
        level = {"info": log.info, "warning": log.warning, "error": log.error}[f.severity]
        level("[validate:%s] %s", f.check, f.message)
    return findings
