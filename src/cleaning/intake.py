"""Intake checks for an arbitrary upload: structural and physical defects, each detected, counted and reported.

The cleaner (``src.cleaning.record.clean``) was built against one file whose defects were known. An arbitrary upload
is not that tidy, so before it reaches the cleaner every defect below is looked for and appears in the report with a
count, ZERO INCLUDED: a report that lists only what it found cannot be told apart from one that failed to look.

Each defect is fixed, quarantined (left for ``clean``'s own flag, which keeps the row out of training), or stated as
the reason the dataset is refused. Unit, scale, clock and format defects go through the repair ladder
(``src.cleaning.repair``): a repair is applied only when a test against the data passes, its rows are quarantined when
it fails, and the dataset is refused only when a required field stays unusable after every candidate. Nothing here reads a model output; the ``ratio_low`` performance-ratio exclusion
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

STRING_SENTINELS = {"", "na", "n/a", "#n/a", "null", "none", "nan", "-", "--", "?", "missing", "nodata", "no data",
                    "#value!", "#div/0!", "err", "n.a.", "nil"}
# Sentinel-SHAPED values. Always-sentinel: the negative logger defaults no physical PV channel reads. Positive ones
# (9999 ...) are sentinels only when far outside the column's own distribution (CFG.SENTINEL_ROBUST_K x IQR), so a
# large plant's genuine 9,999 W is never nulled.
NUMERIC_SENTINELS = (-999.0, -9999.0, -99999.0, -999.9, -9999.9)
POSITIVE_SENTINELS = (999.0, 9999.0, 99999.0, 999.9, 9999.9)
NUMERIC_SHARE = CFG.INTAKE_NUMERIC_SHARE
MIXED_SHARE = CFG.MIXED_SHARE
ZERO_SENTINEL_MIN_GT = CFG.SUNLIT_W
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
    quarantined: list = field(default_factory=list)   # rows taken out of the frame: kept here with their reason
    clamped: dict = field(default_factory=dict)       # column -> values clamped (only irradiance in [-4, 0))
    co_null: list = field(default_factory=list)       # [{"columns": [...], "rows": n}] discovered per file
    repairs: list = field(default_factory=list)       # the repair ladder's records (src.cleaning.repair): DATA evidence
    clock_offset_hours: Optional[float] = None        # a naive clock's UTC offset, when the repair ladder confirmed it
    columns_dropped: list = field(default_factory=list)   # [{"column", "reason"}]: every column that left the frame
    imputed_times: list = field(default_factory=list)     # timestamps of rows with at least one gap-filled input
    trailing_weather_rows: int = 0    # rows at the end with weather but no power: set aside, never predicted here

    def quarantine(self, rows: pd.DataFrame, reason: str) -> None:
        """Rows that cannot stay in the frame are never deleted: they are kept with the reason they left."""
        if len(rows):
            q = rows.copy()
            q.insert(0, "quarantine_reason", reason)
            self.quarantined.append(q)

    def quarantine_frame(self) -> pd.DataFrame:
        return pd.concat(self.quarantined, ignore_index=True) if self.quarantined else pd.DataFrame()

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
def trailing_weather_message(n: int) -> str:
    """What the Data page and the report say about the trailing weather-only rows (one wording for both)."""
    return (f"{n:,} rows with weather but no power at the end were set aside; the app does not predict them. "
            "Use the Forecast page's Replay or Live mode.")


def _is_sentinel_text(v) -> bool:
    return isinstance(v, str) and v.strip().lower() in STRING_SENTINELS


def _looks_like_time(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    vals = s.dropna().astype(str).head(200)
    if vals.empty:
        return False
    from src.cleaning.repair import DEC, EU
    v = vals.str.strip()
    # a decimal-comma number is a NUMBER: dateutil reads '49,9' as the year 2049, which made a °F column a time column
    num = (pd.to_numeric(v, errors="coerce").notna() | v.str.match(DEC) | v.str.match(EU)).mean()
    when = pd.to_datetime(vals, errors="coerce", format="mixed").notna().mean()
    return when >= NUMERIC_SHARE and num < 0.5


def _far_positive_sentinel(s: pd.Series) -> pd.Series:
    """Positive sentinel-shaped values lying far outside the rest of the column."""
    cand = s.isin(POSITIVE_SENTINELS)
    if not cand.any():
        return cand
    rest = s[~cand].dropna()
    if len(rest) < 4:
        return cand
    q1, med, q3 = rest.quantile([0.25, 0.5, 0.75])
    spread = max(float(q3 - q1), 1e-9)
    return cand & ((s - med).abs() > CFG.SENTINEL_ROBUST_K * spread)


def intake_raw(raw: pd.DataFrame, disabled=()) -> tuple[pd.DataFrame, IntakeResult]:
    """Repeated header rows dropped and decimal commas reparsed (each only on a passing test: src.cleaning.repair),
    sentinels to null, text in numeric columns coerced or nulled, whole-null columns and rows removed."""
    from src.cleaning import repair as R
    res = IntakeResult()
    led = R.Ledger(disabled)
    df = raw.copy()
    hdr = R.header_rows(df, led, res.quarantine)
    if hdr.any():
        df = df.loc[~hdr]
    n_text_sent, n_num_sent, per_col_sent, per_col_num = 0, 0, {}, {}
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
            txt = non_null.astype(str).str.strip()
            # a comma is stripped as a thousands separator only where every group after it has three digits
            thou = txt.str.match(R.THOUSANDS)
            num = pd.to_numeric(txt.where(~thou, txt.str.replace(",", "", regex=False)), errors="coerce")
            dec = R.decimal_comma(str(c), txt[non_null.map(lambda v: isinstance(v, str))], led)
            if dec is not None:
                num.loc[dec.index] = dec.to_numpy(float)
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
            is_num_sent = s.isin(NUMERIC_SENTINELS) | _far_positive_sentinel(s)
            if is_num_sent.any():
                n_num_sent += int(is_num_sent.sum())
                per_col_num[str(c)] = per_col_num.get(str(c), 0) + int(is_num_sent.sum())
                s = s.mask(is_num_sent)
        df[c] = s
    sent_detail = ", ".join(f"{k}: {v}" for k, v in per_col_sent.items())
    num_detail = ", ".join(f"{k}: {v}" for k, v in per_col_num.items())
    res.add("Sentinel standing in for null (text: NA, N/A, null, missing, empty ...)", n_text_sent, "fixed",
            "converted to null before any statistic" + (f" ({sent_detail})" if sent_detail else ""))
    res.add("Sentinel standing in for null (numeric: -999, -9999, 9999 ...)", n_num_sent, "fixed",
            "read back as real numbers they poison every mean; converted to null before any statistic"
            + (f" ({num_detail})" if num_detail else ""))
    res.add("Text in a numeric column", n_coerced + n_nulled, "fixed",
            f"{n_coerced} coerced to numbers, {n_nulled} nulled"
            + (f" ({'; '.join(f'{k}: {v}' for k, v in per_col_text.items())})" if per_col_text else ""))
    empty_cols = [str(c) for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=empty_cols)
    res.columns_dropped += [{"column": c, "reason": "entirely empty"} for c in empty_cols]
    res.add("Null: whole column", len(empty_cols), "fixed",
            ("dropped, not imputed: " + ", ".join(empty_cols)) if empty_cols else "")
    blank_rows = df.isna().all(axis=1)
    df = df.loc[~blank_rows].reset_index(drop=True)
    res.add("Null: whole row", int(blank_rows.sum()), "fixed", "dropped")
    if not any(r.defect == R.DECIMAL for r in led.records):
        led.none(R.DECIMAL)
    res.repairs = led.table()
    return df, res


# --------------------------------------------------------------------------- phase 2: with the confirmed mapping
def _canonical_values(df: pd.DataFrame, m: ColumnMapping) -> pd.DataFrame:
    """Mapped columns in canonical units (for physical checks only; the frame that is returned stays raw)."""
    from src.schema import to_canonical
    can, _ = to_canonical(df, m)
    can.index = df.index
    return can[[c for c in can.columns if c in m.columns and c != TIMESTAMP]].apply(pd.to_numeric, errors="coerce")


def co_null_groups(df: pd.DataFrame, min_rows: int = 2) -> list[dict]:
    """Sets of >= 2 columns whose rows-missing pattern is identical (and non-trivial): they come from one instrument."""
    nulls = df.isna()
    groups: dict[bytes, list[str]] = {}
    for c in df.columns:
        k = int(nulls[c].sum())
        if min_rows <= k < len(df):
            groups.setdefault(np.packbits(nulls[c].to_numpy()).tobytes(), []).append(str(c))
    return [{"columns": cols, "rows": int(nulls[cols[0]].sum())} for cols in groups.values() if len(cols) > 1]


def second_temperature_scale(v: pd.Series, t: pd.Series, *, module: bool) -> Optional[dict]:
    """Rows of a temperature column that sit on a second unit scale (°F or kelvin) beside the main °C one.

    Two tests, unioned: (1) values impossible in °C (src.physics bounds) that convert back from °F or kelvin into the
    column's own °C range; (2) whole days whose median sits far from the neighbouring days' in °C but on them once
    converted from °F (catches °F days whose numbers would still be possible in °C). Never converts anything.
    """
    from src import physics as PH
    v = pd.to_numeric(v, errors="coerce")
    band = PH.MODULE_TEMP_C if module else PH.AIR_TEMP_C
    ok = v.notna()
    in_c = v.between(*band)
    base = v[in_c & ok]
    if len(base) < 4:
        return None
    lo, hi = base.quantile([0.01, 0.99])
    pad = 0.25 * max(float(hi - lo), 1.0)
    found = {}
    for scale, back in (("°F", lambda x: (x - 32.0) * 5.0 / 9.0), ("K", lambda x: x - PH.KELVIN_OFFSET)):
        found[scale] = ok & ~in_c & back(v).between(lo - pad, hi + pad)
    # day-level °F test
    day = pd.Series(pd.to_datetime(t).dt.normalize().to_numpy(), index=v.index)
    med = v.groupby(day).median().dropna()
    if len(med) >= 3:
        spread = float((med - med.median()).abs().median()) * 1.4826 or 1.0
        neigh = med.rolling(5, center=True, min_periods=2).median().fillna(med.median())
        far_in_c = (med - neigh).abs() > 4 * spread
        # a SCREEN, not the decision: the °F reading lands nearer the neighbouring days than the °C reading by more
        # than the far threshold (the repair ladder's same-hour test decides whether a conversion is applied)
        near_in_f = ((med - 32.0) * 5.0 / 9.0 - neigh).abs() <= np.maximum(
            2 * spread, (med - neigh).abs() - 4 * spread)
        f_days = med.index[far_in_c & near_in_f]
        if len(f_days):
            found["°F"] = found["°F"] | (day.isin(f_days) & ok)
    scale, rows = max(found.items(), key=lambda kv: int(kv[1].sum()))
    n = int(rows.sum())
    if n >= CFG.MIXED_SCALE_MIN_ROWS or (n and n >= MIXED_SHARE * int(ok.sum())):
        days = sorted({str(d.date()) for d in pd.to_datetime(t[rows])})
        more = " ..." if len(days) > 5 else ""
        return {"scale": scale, "n_rows": n, "days": days, "mask": rows.reindex(v.index).fillna(False).astype(bool),
                "why": f"{n} values are on a {scale} scale beside °C (on {', '.join(days[:5])}{more})"}
    return None


TRAINING_DECIDES = ("whether a model can be trained is decided after cleaning, from alpha: some irradiance regime must "
                    "retain (1 - alpha) / alpha clean calibration rows (src.quality.training_signal); otherwise the "
                    "physics chain, which needs no training")


def volume_checks(res: IntakeResult, t: pd.Series, daylight: pd.Series, daylight_rung: str) -> None:
    """The one volume refusal, on the daylight mask the daylight ladder produced (never a fixed hour window). There is
    no fixed minimum row or day count: a short record goes on to cleaning, and training decides from alpha."""
    n_day = int(daylight.sum())
    if n_day == 0:
        res.refuse("No daylight rows", 0, f"no row is in daylight ({daylight_rung}): there is nothing to model. Fix: "
                                          "upload a record that includes daytime measurements")
    else:
        res.add("No daylight rows", 0, "refused", f"{n_day} daylight rows ({daylight_rung})")
    days = int(pd.to_datetime(t[daylight.to_numpy()]).dt.normalize().nunique())
    if res.refusal is None:
        res.add("Too few rows to train", 0, "refused", f"{days} days with daylight data; {TRAINING_DECIDES}")


def intake_mapped(raw: pd.DataFrame, m: ColumnMapping, *,
                  defer_volume: bool = False, disabled=()) -> tuple[pd.DataFrame, IntakeResult]:
    """Every structural and physical check that needs to know which column is which. Returns the fixed raw frame.

    The repair ladder (src.cleaning.repair) runs twice inside it: the timestamp repairs (daylight saving, clock
    offset) before sorting and de-duplication, the value repairs after the canonical units. ``disabled``: repair ids a
    person reverted; their rows are quarantined instead."""
    from src.cleaning import repair as R
    res = IntakeResult()
    led = R.Ledger(disabled)
    df = raw.copy()
    tcol = m.source(TIMESTAMP)

    # ---- timestamp: absent or unparseable -> refuse, naming the column tried
    if not tcol or tcol not in df.columns:
        res.refuse("No parseable timestamp column", 1, f"tried '{tcol or 'none mapped'}': not in the file. "
                                                       "Fix: include a time column")
        return df, res
    t = pd.to_datetime(df[tcol], errors="coerce", format="mixed")
    bad_mask = df[tcol].notna() & t.isna()
    bad = int(bad_mask.sum())
    if t.notna().sum() == 0:
        res.refuse("No parseable timestamp column", len(df), f"column '{tcol}': none of its {len(df)} values can be "
                                                            "read as a date. Fix: export the time column as dates "
                                                            "(e.g. 2012-03-05 18:00) and upload again")
        return df, res
    res.add("No parseable timestamp column", 0, "refused", f"'{tcol}' parses")
    res.quarantine(df.loc[bad_mask], f"timestamp in '{tcol}' could not be read as a date")
    res.add("Timestamp unparseable (individual rows)", bad, "quarantined",
            f"{bad} rows whose time could not be read: quarantined, not deleted" if bad else "")
    empty_t = df[tcol].isna()
    res.quarantine(df.loc[empty_t], f"no timestamp in '{tcol}'")
    missing_t = t.isna()
    df, t = df.loc[~missing_t], t.loc[~missing_t]
    res.add("Timestamp empty", int(empty_t.sum()), "quarantined", "rows without a timestamp: quarantined")

    # ---- timezone: never assumed silently
    tz = getattr(t.dt, "tz", None)
    if tz is None:
        res.assumptions.append(f"'{tcol}' carries no timezone: read as site local standard time")
        res.add("Timezone absent or ambiguous", 1, "reported",
                f"'{tcol}' carries no timezone: assumed site local standard time, stated on screen")
    else:
        res.add("Timezone absent or ambiguous", 0, "reported", f"timezone in the data: {tz}")
        t = t.dt.tz_convert(None)

    # ---- repair ladder, timestamps: daylight-saving steps and clock offset, tested on solar noon (before sorting and
    # de-duplication, which a one-hour shift changes)
    df[tcol] = t
    # exact repeats of a whole row (a double write) leave BEFORE the shift: shifted on one copy and not the other they
    # would stop colliding and a wrong-time row would survive. Rows that share a time but disagree stay: on a clock
    # that ran an hour ahead they are the overlap the shift resolves
    exact = df.duplicated(keep="first")
    n_exact = int(exact.sum())
    res.quarantine(df.loc[exact], "duplicate timestamp (the first row at that time is kept)")
    df, t = df.loc[~exact], t.loc[~exact]
    if m.source(IRRADIANCE) in df.columns:
        g0 = _canonical_values(df, m).get(IRRADIANCE)
        if g0 is not None:
            t, dst_rows = R.daylight_saving(df, t, g0, led, tcol)
            if dst_rows.any():
                res.quarantine(df.loc[dst_rows], f"{R.DST}: the shift failed its test")
                df, t, g0 = df.loc[~dst_rows], t.loc[~dst_rows], g0.loc[~dst_rows]
            t, res.clock_offset_hours = R.clock_offset(raw, t, g0, tz is not None, led, tcol)
    else:
        for d in (R.DST, R.CLOCK):
            led.add(R.Repair(R._slug(d), d, tcol, "not testable", detail="no irradiance column"))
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
    res.quarantine(df.loc[~keep], "duplicate timestamp (the first row at that time is kept)")
    df, t = df.loc[keep], t.loc[keep]
    n_dup, agree = n_dup + n_exact, agree + n_exact
    res.add("Duplicate timestamps", n_dup, "fixed",
            f"deduped keeping the first; {agree} agreed exactly, {n_dup - agree} disagreed" if n_dup else "")
    df = df.reset_index(drop=True)
    t = t.reset_index(drop=True)

    # ---- leading / trailing null runs in the TARGET: the record starts at the first measured power, ends at the last
    psrc = m.source(POWER)
    meas = [psrc] if psrc in df.columns else [s for c, s in m.columns.items() if c != TIMESTAMP and s in df.columns]
    any_val = df[meas].notna().any(axis=1).to_numpy() if meas else np.ones(len(df), bool)
    if any_val.any():
        first, last = int(np.argmax(any_val)), len(any_val) - int(np.argmax(any_val[::-1])) - 1
    else:
        first, last = len(df), -1
    lead, trail = first, len(df) - 1 - last
    weather = [s for c, s in m.columns.items() if c not in (TIMESTAMP, POWER) and s in df.columns]
    if psrc in df.columns and weather:
        res.trailing_weather_rows = int(df.iloc[last + 1:][weather].notna().any(axis=1).sum())
    res.quarantine(df.iloc[:first], f"leading rows before the first measured {psrc or 'value'}")
    res.quarantine(df.iloc[last + 1:], f"trailing rows after the last measured {psrc or 'value'}")
    df, t = df.iloc[first:last + 1].reset_index(drop=True), t.iloc[first:last + 1].reset_index(drop=True)
    res.add("Null: leading or trailing (target)", lead + trail, "quarantined",
            f"{lead} rows from the start and {trail} from the end have no {psrc or 'measured value'}: truncated to "
            "quarantine" if lead + trail else "")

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

    # ---- repair ladder, values: cumulative energy, sign flips, mixed and whole-column scales, temperature units,
    # swapped temperatures. Each repair is applied only when its test against the data passes; otherwise its rows are
    # quarantined; the dataset is refused only when a REQUIRED field is unusable after every candidate failed.
    reasons, dropped = R.value_repairs(df, raw, t, can, m, led)
    res.dropped_features.extend(c for c in dropped if c not in res.dropped_features)
    for c in dropped:                                  # an optional column no repair could make usable
        rec = next((r for r in reversed(led.records) if r.column == m.columns.get(c)), None)
        res.columns_dropped.append({"column": c, "source": m.columns.get(c), "reason": "unrepairable: "
                                    + (rec.detail.split(" — ", 1)[-1] if rec and rec.detail else "repair ladder")})
    q = reasons.notna()
    for why, idx in reasons[q].groupby(reasons[q]).groups.items():
        res.quarantine(df.loc[idx], f"repair ladder — {why}")
    if q.any():
        df, t, can = df.loc[~q].reset_index(drop=True), t.loc[~q].reset_index(drop=True), can.loc[~q].reset_index(
            drop=True)
    dropped_src = {m.columns.get(c) for c in dropped}
    units = [r for r in led.records if r.defect in (R.TEMP_UNITS, R.MIXED_SCALE, R.WHOLE_SCALE)
             and r.outcome in ("repaired", "quarantined", "refused", "reverted")]
    if led.refusal:
        res.refuse(led.refusal["rule"], led.refusal["count"], led.refusal["detail"])
        if led.refusal["rule"] != "Mixed units in one column":
            res.add("Mixed units in one column", 0, "refused")
    elif units:
        worst = next(o for o in ("quarantined", "reverted", "repaired") if any(r.outcome == o for r in units))
        res.add("Mixed units in one column", sum(r.rows for r in units),
                {"reverted": "quarantined"}.get(worst, worst),
                "; ".join(f"{r.column}: column dropped from the features" if r.column in dropped_src else
                          f"{r.column}: {r.rows} rows {r.outcome}" for r in units)
                + " (repair ladder: each conversion applied only on a passing test)")
    else:
        res.add("Mixed units in one column", 0, "refused")

    # ---- impossible values, PHYSICS bounds only (src.physics): quarantined by the cleaner's flags, counted here.
    # Irradiance has no fixed ceiling: Sa + allowance at that date (needs no location); the location-dependent QCRad
    # limits run in src.qc once the location ladder has run.
    from src import physics as PH
    from src.qc import extraterrestrial
    parts, n_imp = [], 0
    for c, (lo, hi) in PH.bounds().items():
        if c in can:
            k = int(((can[c] < lo) | (can[c] > hi)).sum())
            if k:
                parts.append(f"{c} outside [{lo:g}, {hi:g}]: {k}")
            n_imp += k
    if POWER in can:
        k = int((can[POWER] < 0).sum())
        if k:
            parts.append(f"power below 0: {k}")
        n_imp += k
    if IRRADIANCE in can:
        g = can[IRRADIANCE]
        sa = pd.Series(extraterrestrial(t), index=g.index)
        below = int((g < PH.IRRADIANCE_LB_PHYSICAL).sum())
        above = int((g > sa + PH.POA_ALLOWANCE_W).sum())
        if below:
            parts.append(f"irradiance below {PH.IRRADIANCE_LB_PHYSICAL:g} W/m²: {below}")
        if above:
            parts.append(f"irradiance above Sa + {PH.POA_ALLOWANCE_W:g} W/m² at its date: {above}")
        n_imp += below + above
        neg = (g < 0) & (g >= PH.IRRADIANCE_LB_PHYSICAL)
        res.clamped[IRRADIANCE] = int(neg.sum())
        if neg.any():
            df.loc[neg, m.columns[IRRADIANCE]] = 0.0
            can.loc[neg, IRRADIANCE] = 0.0
        res.add("Negative irradiance within the radiometer offset (-4 to 0 W/m²)", int(neg.sum()), "fixed",
                "clamped to 0, the one permitted clip (Long & Dutton p.1)")
    res.add("Impossible values (physics bounds)", n_imp, "quarantined",
            ("; ".join(parts) + " (rows kept, flagged, out of training)") if parts else "")

    # ---- constant / zero-variance columns: features dropped from the model; any other column noted (the cleaner's
    # first step drops it from the cleaned frame with the same evidence)
    for c in FEATURES:
        if c in can and c != IRRADIANCE and can[c].dropna().nunique() <= 1 and can[c].notna().any():
            res.dropped_features.append(c)
            res.columns_dropped.append({"column": c, "source": m.columns.get(c),
                                        "reason": "constant: carries no information"})
    used = set(m.columns.values())
    const_aux = [str(c) for c in df.columns if c not in used and df[c].notna().any() and df[c].nunique(dropna=True) <= 1]
    parts = ([f"dropped from features: {', '.join(res.dropped_features)}"] if res.dropped_features else []) + (
        [f"constant, carries no information: {', '.join(const_aux)}"] if const_aux else [])
    res.columns_dropped += [{"column": c, "reason": "constant: carries no information"} for c in const_aux]
    res.add("Constant or zero-variance column", len(res.dropped_features) + len(const_aux), "fixed", "; ".join(parts))

    # ---- columns that go null together, discovered from THIS file (not a remembered list of electrical columns)
    groups = co_null_groups(df.drop(columns=[tcol]))
    res.co_null = groups
    psrc = m.source(POWER)
    detail = "; ".join(f"{', '.join(g['columns'])}: null together on {g['rows']} rows"
                       + (" (includes the target: quarantined as null_target, never imputed)" if psrc in g["columns"]
                          else "") for g in groups)
    res.add("Columns null together (one instrument)", sum(g["rows"] for g in groups), "reported", detail)

    # ---- scattered nulls: per column; features gap-filled where the rules_v1 method applies (one missing step)
    from src.cleaning.rules import load as load_rules
    gaps = load_rules()["gaps"]
    per, total = [], 0
    filled_any = np.zeros(len(df), bool)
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
                filled_any |= ok
        per.append(f"{src}: {int(miss.sum())}" + (f" ({filled} gap-filled, marked imputed)" if filled else
                                                  (" (power is never imputed)" if c == POWER else "")))
    res.imputed_times = [str(x) for x in pd.to_datetime(pd.Series(np.asarray(t))[filled_any])]
    res.add("Null: scattered", total, "fixed" if res.imputed else "reported",
            ("; ".join(per) + f"; method: {gaps['method']}") if per else "")

    res.repairs = led.table()
    if defer_volume:                   # the ingestion graph runs the daylight ladder first, then volume_checks
        return df.reset_index(drop=True), res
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
    if res.refusal is None:
        res.add("Too few rows to train", 0, "refused", f"{days} days with daylight data; {TRAINING_DECIDES}")
    return df.reset_index(drop=True), res
