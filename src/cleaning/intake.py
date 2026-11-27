"""Intake checks for an arbitrary upload: structural and physical defects, each detected, counted and reported.

The cleaner (``src.cleaning.record.clean``) was built against one file whose defects were known. An arbitrary upload
is not that tidy, so before it reaches the cleaner every defect below is looked for and appears in the report with a
count, ZERO INCLUDED: a report that lists only what it found cannot be told apart from one that failed to look.

Each defect is fixed, quarantined (left for ``clean``'s own flag, which keeps the row out of training), or stated as
the reason the dataset is refused. Nothing here reads a model output; the ``ratio_low`` performance-ratio exclusion
stays in ``clean``.

Two phases, so that no statistic is computed over a sentinel:

* :func:`intake_raw` runs on the raw upload BEFORE schema detection: null sentinels (``-999``, ``NA``, ``null``,
  ``N/A``, ``""`` ...) become null, text in numeric columns is coerced or nulled, whole-null columns and rows go.
* :func:`intake_mapped` runs after the mapping is confirmed, still on the raw frame (own vocabulary), so the fixed
  frame is what cleaning AND training read: timestamps, ordering, duplicates, sampling interval, leading and trailing
  null runs, zeros where zero is physically impossible, scattered nulls (single-step gap-fill, the method of
  ``rules_v1``), constant columns, mixed units, impossible values, timezone, daylight, history volume.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import IRRADIANCE, POWER, TIMESTAMP, ColumnMapping

STRING_SENTINELS = {"", "na", "n/a", "#n/a", "null", "none", "nan", "-", "--", "?"}
NUMERIC_SENTINELS = (-999.0, -9999.0, -99999.0, -999.9, -9999.9)
NUMERIC_SHARE = 0.8              # a column whose non-null values are >= 80 % numbers is a numeric column
MIXED_SHARE = 0.05               # each of two unit scales must hold >= 5 % of the rows to call the column mixed
ZERO_SENTINEL_MIN_GT = 200.0     # a sunlit module or the air at exactly 0 °C under >= 200 W/m² is a logger default
TEMPERATURES = ("module_temp", "ambient_temp")
FEATURES = ("irradiance", "module_temp", "ambient_temp", "wind_speed")


@dataclass
class Defect:
    defect: str
    count: int
    action: str                  # fixed | quarantined | refused | reported | not applicable
    detail: str = ""


@dataclass
class IntakeResult:
    defects: list = field(default_factory=list)
    refusal: Optional[dict] = None          # {"rule", "count", "detail"} when the dataset is refused
    imputed: dict = field(default_factory=dict)       # column -> number of values gap-filled
    dropped_features: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)

    def add(self, defect: str, count: int, action: str, detail: str = "", *, force: bool = False) -> None:
        """A zero count is reported as such ("none found"), never omitted."""
        self.defects.append(Defect(defect, int(count), action if (count or force) else "none found", detail))

    def refuse(self, rule: str, count: int, detail: str) -> None:
        self.add(rule, count, "refused", detail, force=True)
        if self.refusal is None:
            self.refusal = {"rule": rule, "count": int(count), "detail": detail}

    def table(self) -> list[dict]:
        return [asdict(d) for d in self.defects]


# --------------------------------------------------------------------------- phase 1: before schema detection
def _is_sentinel_text(v) -> bool:
    return isinstance(v, str) and v.strip().lower() in STRING_SENTINELS


def _looks_like_time(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    vals = s.dropna().astype(str).head(200)
    if vals.empty:
        return False
    num = pd.to_numeric(vals, errors="coerce").notna().mean()
    when = pd.to_datetime(vals, errors="coerce", format="mixed").notna().mean()
    return when >= NUMERIC_SHARE and num < 0.5


def intake_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, IntakeResult]:
    """Sentinels to null, text in numeric columns coerced or nulled, whole-null columns and rows removed."""
    res = IntakeResult()
    df = raw.copy()
    n_text_sent, n_num_sent, per_col_sent = 0, 0, {}
    n_coerced, n_nulled, per_col_text = 0, 0, {}
    for c in df.columns:
        s = df[c]
        if _looks_like_time(s):
            continue
        is_text_sent = s.map(_is_sentinel_text)
        if is_text_sent.any():
            n_text_sent += int(is_text_sent.sum())
            per_col_sent[str(c)] = per_col_sent.get(str(c), 0) + int(is_text_sent.sum())
            s = s.mask(is_text_sent)
        if s.dtype == object:
            non_null = s.dropna()
            num = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
            if len(non_null) and num.notna().mean() >= NUMERIC_SHARE:
                was_text = non_null.map(lambda v: isinstance(v, str))
                coerced = int((was_text & num.notna()).sum())
                nulled = int(num.isna().sum())
                n_coerced += coerced
                n_nulled += nulled
                if coerced or nulled:
                    per_col_text[str(c)] = f"{coerced} coerced, {nulled} nulled"
                s = pd.Series(np.nan, index=s.index, dtype=float)
                s.loc[num.index] = num.to_numpy(float)
        if pd.api.types.is_numeric_dtype(s):
            is_num_sent = s.isin(NUMERIC_SENTINELS)
            if is_num_sent.any():
                n_num_sent += int(is_num_sent.sum())
                per_col_sent[str(c)] = per_col_sent.get(str(c), 0) + int(is_num_sent.sum())
                s = s.mask(is_num_sent)
        df[c] = s
    sent_detail = ", ".join(f"{k}: {v}" for k, v in per_col_sent.items())
    res.add("Sentinel standing in for null (text: NA, N/A, null, empty ...)", n_text_sent, "fixed",
            "converted to null before any statistic" + (f" ({sent_detail})" if sent_detail else ""))
    res.add("Sentinel standing in for null (numeric: -999, -9999 ...)", n_num_sent, "fixed",
            "converted to null before any statistic")
    res.add("Text in a numeric column", n_coerced + n_nulled, "fixed",
            f"{n_coerced} coerced to numbers, {n_nulled} nulled"
            + (f" ({'; '.join(f'{k}: {v}' for k, v in per_col_text.items())})" if per_col_text else ""))
    empty_cols = [str(c) for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=empty_cols)
    res.add("Null: whole column", len(empty_cols), "fixed",
            ("dropped, not imputed: " + ", ".join(empty_cols)) if empty_cols else "")
    blank_rows = df.isna().all(axis=1)
    df = df.loc[~blank_rows].reset_index(drop=True)
    res.add("Null: whole row", int(blank_rows.sum()), "fixed", "dropped")
    return df, res


# --------------------------------------------------------------------------- phase 2: with the confirmed mapping
def _canonical_values(df: pd.DataFrame, m: ColumnMapping) -> pd.DataFrame:
    """Mapped columns in canonical units (for physical checks only; the frame that is returned stays raw)."""
    from src.schema import to_canonical
    can, _ = to_canonical(df, m)
    can.index = df.index
    return can[[c for c in can.columns if c in m.columns and c != TIMESTAMP]].apply(pd.to_numeric, errors="coerce")


def _mixed_scale(v: pd.Series, lo_band: tuple, hi_band: tuple) -> tuple[int, int]:
    v = v.dropna()
    if v.empty:
        return 0, 0
    lo = int(v.between(*lo_band).sum())
    hi = int(v.between(*hi_band).sum())
    return lo, hi


def intake_mapped(raw: pd.DataFrame, m: ColumnMapping, *, n_min_days: int = CFG.MIN_TRAIN_DAYS
                  ) -> tuple[pd.DataFrame, IntakeResult]:
    """Every structural and physical check that needs to know which column is which. Returns the fixed raw frame."""
    res = IntakeResult()
    df = raw.copy()
    tcol = m.source(TIMESTAMP)

    # ---- timestamp: absent or unparseable -> refuse, naming the column tried
    if not tcol or tcol not in df.columns:
        res.refuse("Timestamp column absent", 1, f"tried '{tcol or 'none mapped'}': not in the file")
        return df, res
    t = pd.to_datetime(df[tcol], errors="coerce", format="mixed")
    bad = int((df[tcol].notna() & t.isna()).sum())
    if bad or t.notna().sum() == 0:
        res.refuse("Timestamp unparseable", bad or len(df), f"column '{tcol}': {bad or len(df)} values could not be "
                                                           "read as dates")
        return df, res
    res.add("Timestamp unparseable", 0, "refused")
    missing_t = t.isna()
    df, t = df.loc[~missing_t], t.loc[~missing_t]
    res.add("Timestamp empty", int(missing_t.sum()), "fixed", "rows without a timestamp dropped")

    # ---- timezone: never assumed silently
    tz = getattr(t.dt, "tz", None)
    if tz is None:
        res.assumptions.append(f"'{tcol}' carries no timezone: read as site local standard time")
        res.add("Timezone absent or ambiguous", 1, "reported",
                f"'{tcol}' carries no timezone: assumed site local standard time, stated on screen")
    else:
        res.add("Timezone absent or ambiguous", 0, "reported", f"timezone in the data: {tz}")
        t = t.dt.tz_convert(None)
    df[tcol] = t

    # ---- unsorted
    back = int((t.diff().dt.total_seconds() < 0).sum())
    order = np.argsort(t.to_numpy(), kind="stable")
    df, t = df.iloc[order], t.iloc[order]
    res.add("Unsorted or out-of-order timestamps", back, "fixed", "sorted by timestamp" if back else "")

    # ---- duplicates: did the duplicated rows agree?
    dup = t.duplicated(keep=False)
    n_dup = int(t.duplicated().sum())
    agree = 0
    if n_dup:
        g = df.loc[dup].groupby(tcol, sort=False)
        agree = int(sum(len(x) - 1 for _, x in g if len(x.drop_duplicates()) == 1))
    keep = ~t.duplicated()
    df, t = df.loc[keep], t.loc[keep]
    res.add("Duplicate timestamps", n_dup, "fixed",
            f"deduped keeping the first; {agree} agreed exactly, {n_dup - agree} disagreed" if n_dup else "")
    df = df.reset_index(drop=True)
    t = t.reset_index(drop=True)

    # ---- leading / trailing null runs (no measured value at all)
    meas = [s for c, s in m.columns.items() if c != TIMESTAMP and s in df.columns]
    any_val = df[meas].notna().any(axis=1).to_numpy() if meas else np.ones(len(df), bool)
    if any_val.any():
        first, last = int(np.argmax(any_val)), len(any_val) - int(np.argmax(any_val[::-1])) - 1
    else:
        first, last = len(df), -1
    lead, trail = first, len(df) - 1 - last
    df, t = df.iloc[first:last + 1].reset_index(drop=True), t.iloc[first:last + 1].reset_index(drop=True)
    res.add("Null: leading or trailing", lead + trail, "fixed",
            f"truncated {lead} rows from the start and {trail} from the end" if lead + trail else "")

    # ---- irregular sampling interval: reported, never resampled
    diffs = (t.diff().dt.total_seconds() / 60).dropna()
    if len(diffs):
        vc = diffs.value_counts()
        dominant = float(vc.index[0])
        off = int((diffs != dominant).sum())
        dist = ", ".join(f"{k:g} min: {v}" for k, v in vc.head(5).items())
        res.add("Irregular sampling interval", off, "reported",
                f"dominant {dominant:g} min; distribution {dist}; not resampled")
    else:
        res.add("Irregular sampling interval", 0, "reported", "fewer than two rows")

    can = _canonical_values(df, m)

    # ---- zeros where zero is impossible -> null (a logger default, not a reading)
    n_zero = 0
    if IRRADIANCE in can:
        sunlit = can[IRRADIANCE] >= ZERO_SENTINEL_MIN_GT
        for c in TEMPERATURES:
            if c in can:
                z = sunlit & (can[c] == 0)
                n_zero += int(z.sum())
                df.loc[z, m.columns[c]] = np.nan
                can.loc[z, c] = np.nan
    res.add("Sentinel standing in for null (0 where zero is impossible)", n_zero, "fixed",
            f"exactly 0 °C under >= {ZERO_SENTINEL_MIN_GT:.0f} W/m² converted to null before any statistic")

    # ---- mixed units in one column -> refuse, do not guess
    mixed = []
    if POWER in can and IRRADIANCE in can:
        day = can[IRRADIANCE] >= 200
        ratio = (can.loc[day, POWER] / can.loc[day, IRRADIANCE]).replace([np.inf, -np.inf], np.nan).dropna()
        ratio = ratio[ratio > 0]
        if len(ratio) >= 20:
            lr = np.log10(ratio)
            med = float(lr.median())
            lo, hi = int((lr < med - 2).sum()), int((lr > med + 2).sum())
            n_off = max(lo, hi)
            if n_off >= MIXED_SHARE * len(lr):
                mixed.append((m.columns[POWER], n_off, "two power scales about 1000x apart against irradiance"))
    for c in TEMPERATURES:
        if c in can:
            lo, hi = _mixed_scale(can[c], (-30, 70), (240, 360))
            n = len(can[c].dropna())
            if n and min(lo, hi) >= MIXED_SHARE * n:
                mixed.append((m.columns[c], min(lo, hi), "values on both a °C and a kelvin scale"))
    if IRRADIANCE in can:
        v = can[IRRADIANCE].dropna()
        v = v[v > 0]
        lo, hi = _mixed_scale(v, (0, 1.6), (20, 1600))
        if len(v) and min(lo, hi) >= MIXED_SHARE * len(v):
            mixed.append((m.columns[IRRADIANCE], min(lo, hi), "values on both a kW/m² and a W/m² scale"))
    if mixed:
        col, n, why = mixed[0]
        res.refuse("Mixed units in one column", n, f"column '{col}': {why}")
    else:
        res.add("Mixed units in one column", 0, "refused")

    # ---- impossible values: quarantined by clean's bound_violation flag (counted here by rule)
    bounds = CFG.bounds_by_column()
    parts, n_imp = [], 0
    for c, (lo, hi) in bounds.items():
        if c in can:
            k = int(((can[c] < lo) | (can[c] > hi)).sum())
            if k:
                parts.append(f"{c} outside [{lo:g}, {hi:g}]: {k}")
            n_imp += k
    res.add("Impossible values (negative irradiance or power, temperature out of range)", n_imp, "quarantined",
            ("; ".join(parts) + " (rule bound_violation; rows kept out of training)") if parts else "")

    # ---- constant / zero-variance columns: dropped from features
    for c in FEATURES:
        if c in can and c != IRRADIANCE and can[c].dropna().nunique() <= 1 and can[c].notna().any():
            res.dropped_features.append(c)
    res.add("Constant or zero-variance column", len(res.dropped_features), "fixed",
            ("dropped from features: " + ", ".join(res.dropped_features)) if res.dropped_features else "")

    # ---- scattered nulls: per column; features gap-filled where the rules_v1 method applies (one missing step)
    from src.cleaning.rules import load as load_rules
    gaps = load_rules()["gaps"]
    per, total = [], 0
    for c, src in m.columns.items():
        if c == TIMESTAMP or src not in df.columns:
            continue
        miss = df[src].isna()
        if not miss.any():
            continue
        total += int(miss.sum())
        filled = 0
        if c in FEATURES and c not in res.dropped_features:
            run_id = (miss != miss.shift()).cumsum()
            run_len = miss.groupby(run_id).transform("sum")
            single = miss & (run_len <= gaps["max_impute_steps"])
            interp = pd.Series(pd.to_numeric(df[src], errors="coerce").to_numpy(float), index=t).interpolate(
                method="time", limit=gaps["max_impute_steps"], limit_area="inside").to_numpy()
            ok = single.to_numpy() & ~np.isnan(interp)
            filled = int(ok.sum())
            if filled:
                df.loc[ok, src] = interp[ok]
                res.imputed[c] = filled
        per.append(f"{src}: {int(miss.sum())}" + (f" ({filled} gap-filled, marked imputed)" if filled else
                                                  (" (power is never imputed)" if c == POWER else "")))
    res.add("Null: scattered", total, "fixed" if res.imputed else "reported",
            ("; ".join(per) + f"; method: {gaps['method']}") if per else "")

    # ---- no daylight rows / too few days -> refuse
    if IRRADIANCE in can:
        day = can[IRRADIANCE] >= CFG.NIGHT_IRRADIANCE_W
        n_day = int(day.sum())
        if n_day == 0:
            res.refuse("No daylight rows", 0, f"no row has irradiance >= {CFG.NIGHT_IRRADIANCE_W:g} W/m²: there is "
                                              "nothing to model")
        else:
            res.add("No daylight rows", 0, "refused", f"{n_day} rows at >= {CFG.NIGHT_IRRADIANCE_W:g} W/m²")
        days = int(t[day.to_numpy()].dt.normalize().nunique())
    else:
        days = int(t.dt.normalize().nunique())
    if res.refusal is None and days < n_min_days:
        res.refuse("Too few rows to train", days, f"{days} days with daylight data; the minimum is {n_min_days}")
    elif res.refusal is None:
        res.add("Too few rows to train", 0, "refused", f"{days} days with daylight data (minimum {n_min_days})")
    return df.reset_index(drop=True), res
