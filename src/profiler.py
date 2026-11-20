"""Dataset profiler: everything needed to decide what a new PV file can be used for.

``profile_dataset(path_or_frame)`` returns a :class:`DatasetProfile`: shape, date range, sampling
intervals, duplicates; the PROPOSED column mapping with its evidence; detected units and pending
conversions; suspected leakage with reasons; missing-value co-occurrence; the derived domain;
coverage and gaps; night-row share; and a verdict per capability (cleaning / EDA / training /
prediction) with the reason for anything unavailable.

Profiling never confirms anything. Statistics that need canonical units (leakage, domain) are
computed on a TENTATIVE conversion and labelled as such until the user confirms the mapping.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import (IRRADIANCE, OPTIONAL, POWER, REQUIRED, TIMESTAMP, ColumnMapping, detect_schema)
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class DatasetProfile:
    source: str
    n_rows: int
    n_columns: int
    columns: list[str]
    date_range: Optional[list[str]] = None
    sampling: dict = field(default_factory=dict)
    duplicates: dict = field(default_factory=dict)
    mapping: dict = field(default_factory=dict)          # ColumnMapping.to_dict() (proposal)
    units: dict = field(default_factory=dict)
    pending_conversions: list = field(default_factory=list)
    leakage: dict = field(default_factory=dict)
    missing: dict = field(default_factory=dict)
    derived_domain: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    gaps: dict = field(default_factory=dict)
    night_rows: dict = field(default_factory=dict)
    verdict: dict = field(default_factory=dict)
    tentative: bool = True                                # stats computed before the mapping was confirmed

    def to_dict(self) -> dict:
        return asdict(self)

    def proposed_mapping(self) -> ColumnMapping:
        return ColumnMapping.from_dict(self.mapping)


def read_table(path: Union[str, Path], sheet: Optional[str] = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_excel(path, sheet_name=sheet or 0)


def tentative_canonical(df: pd.DataFrame, mapping: ColumnMapping) -> pd.DataFrame:
    """Canonical frame from the ASSIGNED slots with every detected conversion applied, without
    requiring confirmation — for profiling statistics only, never for training."""
    from src.units import apply_conversions
    out = mapping.rename_to_canonical(df)
    if TIMESTAMP in out.columns:
        out = out.copy()
        out[TIMESTAMP] = pd.to_datetime(out[TIMESTAMP], errors="coerce")
        out = out.loc[out[TIMESTAMP].notna()].sort_values(TIMESTAMP, kind="stable").reset_index(drop=True)
    out, _ = apply_conversions(out, mapping)
    return out


def _missing_cooccurrence(df: pd.DataFrame) -> dict:
    """Null counts per column and groups of columns sharing an identical null pattern."""
    nulls = df.isna()
    counts = {str(c): int(n) for c, n in nulls.sum().items() if n}
    groups: dict[bytes, list[str]] = {}
    for c in df.columns:
        if counts.get(str(c)):
            groups.setdefault(np.packbits(nulls[c].to_numpy()).tobytes(), []).append(str(c))
    shared = [{"columns": cols, "rows": counts[cols[0]]} for cols in groups.values() if len(cols) > 1]
    return {"null_counts": counts, "identical_null_patterns": shared,
            "note": "columns missing in exactly the same rows usually come from the same instrument"}


def profile_dataset(source: Union[str, Path, pd.DataFrame], sheet: Optional[str] = None,
                    name: Optional[str] = None) -> DatasetProfile:
    """Profile a file (csv / xlsx / parquet) or an in-memory frame. Read-only; confirms nothing."""
    from src import validate as V
    from src.leakage import detect_leakage

    df = source if isinstance(source, pd.DataFrame) else read_table(source, sheet)
    label = name or (str(source) if not isinstance(source, pd.DataFrame) else "in-memory frame")
    mapping = detect_schema(df, source_name=label)
    prof = DatasetProfile(source=label, n_rows=len(df), n_columns=df.shape[1], columns=[str(c) for c in df.columns],
                          units=dict(mapping.units), pending_conversions=list(mapping.conversions),
                          missing=_missing_cooccurrence(df))
    reasons: dict[str, list[str]] = {"cleaning": [], "eda": [], "training": [], "prediction": []}
    pending: list[str] = []

    for c in mapping.missing_required:
        if c in mapping.ambiguities:
            pending.append(f"choose the {c} column among {mapping.ambiguities[c]}")
        else:
            reasons["cleaning"].append(f"no plausible '{c}' column found"
                                       + (f" (rejected: {[r['column'] for r in mapping.rejected if r['canonical'] == c]})"
                                          if any(r["canonical"] == c for r in mapping.rejected) else ""))
    for c, cands in mapping.ambiguities.items():
        if c not in REQUIRED:
            pending.append(f"choose the {c} column among {cands}")
    for conv in mapping.conversions:
        pending.append(f"confirm {conv['canonical']} unit conversion {conv['from_unit']} -> {conv['to_unit']} "
                       f"({conv['reason']})")

    can = tentative_canonical(df, mapping) if TIMESTAMP in mapping.columns else None
    if can is not None and len(can):
        t = can[TIMESTAMP]
        prof.date_range = [str(t.min()), str(t.max())]
        diffs = t.diff().dt.total_seconds().div(60).dropna()
        dom = float(diffs.mode().iloc[0]) if len(diffs) else None
        prof.sampling = {"dominant_minutes": dom,
                         "top_intervals_minutes": {float(k): int(v) for k, v in diffs.value_counts().head(5).items()},
                         "model_sampling_minutes": CFG.SAMPLING_MINUTES}
        dup_ts = int(t.duplicated().sum())
        prof.duplicates = {"exact_duplicate_rows": int(df.duplicated().sum()), "duplicate_timestamps": dup_ts}
        if dup_ts and dup_ts > prof.duplicates["exact_duplicate_rows"]:
            reasons["cleaning"].append(f"{dup_ts} duplicate timestamps with differing values (aggregate or "
                                       "de-duplicate the export first)")
        unparsed = len(df) - len(can)
        if unparsed:
            reasons["cleaning"].append(f"{unparsed} unparseable timestamps")
        days = t.dt.normalize()
        prof.coverage = {"n_days": int(days.nunique()),
                         "days_per_month": {int(m): int(n) for m, n in t.dt.date.groupby(t.dt.month).nunique().items()}}
        if not dup_ts:
            gaps = V.detect_gaps(can)
            prof.gaps = {"n_intraday": sum(g["kind"] == "intraday" for g in gaps),
                         "n_missing_day_runs": sum(g["kind"] == "missing_days" for g in gaps),
                         "missing_days_total": int(sum(int(g["duration"].split()[0]) for g in gaps
                                                       if g["kind"] == "missing_days"))}
        if IRRADIANCE in can.columns:
            prof.derived_domain = V.derived_domain(can)
            prof.night_rows = V.night_rows(can)
            if prof.night_rows["n_rows"]:
                prof.night_rows["warning"] = ("night / near-zero rows present: they are trivially predictable and "
                                              "inflate R²; report daylight-only metrics as well")
        if POWER in can.columns:
            try:
                found = detect_leakage(can, POWER)
                inv = {canon: src for canon, src in mapping.columns.items()}
                mapping.leakage = {inv.get(c, c): v for c, v in found.items()}
                prof.leakage = {c: {"rules": v["rules"], "reason": v["reason"]} for c, v in mapping.leakage.items()}
            except Exception as exc:          # profiling must not crash on odd data
                prof.leakage = {"_error": str(exc)}
        if dom is not None and dom != CFG.SAMPLING_MINUTES:
            reasons["prediction"].append(f"sampling is {dom:g} min, not {CFG.SAMPLING_MINUTES} min: the short-horizon "
                                         "forecasters (10/30/60 min lags) cannot be trained; conditional models can")
        trainable_days = prof.coverage["n_days"]
        if trainable_days < CFG.MIN_TRAIN_DAYS:
            reasons["training"].append(f"only {trainable_days} days of data (minimum {CFG.MIN_TRAIN_DAYS})")
        elif trainable_days < CFG.WARN_TRAIN_DAYS:
            reasons.setdefault("warnings", []).append(f"{trainable_days} days of history (< {CFG.WARN_TRAIN_DAYS}): "
                                                      "accuracy measurably worse (see artifacts/learning_curve.md)")
    excluded_canon = [c for c in mapping.excluded_canonical]
    if IRRADIANCE in excluded_canon:
        reasons["training"].append("the irradiance column itself was flagged as leakage — check the mapping")
    absent = [c for c in OPTIONAL if c not in mapping.columns]

    prof.mapping = mapping.to_dict()
    reasons["eda"] = list(reasons["cleaning"])
    reasons["training"] = reasons["cleaning"] + reasons["training"]
    reasons["prediction"] = reasons["training"] + reasons["prediction"]
    ok = {k: not reasons[k] for k in ("cleaning", "eda", "training", "prediction")}
    prof.verdict = {
        "usable_for": ok,
        "reasons": {k: v for k, v in reasons.items() if v},
        "pending_decisions": pending,
        "reduced_feature_set": {"absent_optional_inputs": absent,
                                "excluded_as_leakage": excluded_canon} if (absent or excluded_canon) else None,
        "prediction_note": "prediction needs a model trained on this site (or the physics model, which needs only "
                           "the plant's capacity, tilt and azimuth)",
        "summary": _summary(ok, pending),
    }
    return prof


def _summary(ok: dict, pending: list[str]) -> str:
    usable = [k for k, v in ok.items() if v]
    if not usable:
        return "not usable: see reasons"
    s = "usable for " + ", ".join(usable)
    if pending:
        s += f" after {len(pending)} decision(s): " + "; ".join(pending)
    return s
