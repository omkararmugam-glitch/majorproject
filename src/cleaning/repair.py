"""The repair ladder: detect -> hypothesise a repair -> TEST it against the data -> apply it only if the test passes.

Every defect below is looked for in every upload. When one is found, the repair is taken from a candidate set FIXED IN
THIS FILE (no LLM proposes, tests or approves anything here). It is TESTED by arithmetic against the column's own
behaviour elsewhere: the same hours on the nearest unaffected days, the power/irradiance ratio of the unaffected rows,
or the physics the two temperatures must obey. Each defect ends in one outcome:

  repaired     the test passed: applied, recorded with the test, the measured result before and after, and the margin
  quarantined  a repair was proposed and failed, or none fits: the rows leave training with their reason
  refused      a REQUIRED field is unusable after every candidate failed ("this cannot be fixed", not "this looks odd")
  reverted     a person disabled the repair: the chain re-ran without it and its rows were quarantined instead
  reported     a whole-file property whose repair failed its test: no row is wrong on its own, so none is removed
  not testable the data cannot run the test (for example no stated coordinates): nothing is applied, and the reason is given
  none found   looked for and not present (zero counts are reported, never omitted)

THRESHOLDS. No test uses a fixed cut-off. The unaffected rows of the column are scored by the same statistic against
their own reference, and a repaired value passes when it sits inside ``REPAIR_REFERENCE_QUANTILE`` of that
distribution, in the column's own units of spread. Nothing fitted to one dataset judges another.

A repair is never applied because it is plausible. A conversion that only might be right is not applied: its rows
are quarantined.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src import physics as PH
from src.config import CFG
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, POWER, ColumnMapping

Q = CFG.REPAIR_REFERENCE_QUANTILE
MIN_ROWS = CFG.MIXED_SCALE_MIN_ROWS
TEMPERATURES = (MODULE_TEMP, AMBIENT_TEMP)

# the defects of the ladder, in the order they are reported
TEMP_UNITS = "Mixed temperature units"
MIXED_SCALE = "Mixed power or irradiance scale"
WHOLE_SCALE = "Whole column on the wrong scale"
SWAP = "Module and ambient temperature swapped"
CLOCK = "Clock offset or wrong timezone"
DST = "Daylight-saving discontinuity"
CUMULATIVE = "Cumulative energy where power is expected"
SIGN = "Sign flip on a subset"
DECIMAL = "Decimal comma instead of point"
HEADER = "Repeated header row mid-file"
DEFECTS = (TEMP_UNITS, MIXED_SCALE, WHOLE_SCALE, SWAP, CLOCK, DST, CUMULATIVE, SIGN, DECIMAL, HEADER)

# canonical -> source unit (the inverse of src.units.CONVERTERS), so a repair is written back in the file's own unit
TO_SOURCE: dict[str, Callable] = {"kW": lambda x: x / 1e3, "MW": lambda x: x / 1e6, "kW/m²": lambda x: x / 1e3,
                                  "K": lambda x: x + PH.KELVIN_OFFSET, "°F": lambda x: x * 9.0 / 5.0 + 32.0}


# --------------------------------------------------------------------------- the record
@dataclass
class Repair:
    id: str                       # stable key: what a person disables to revert this repair
    defect: str
    column: str
    outcome: str                  # repaired | quarantined | refused | reverted | reported | not testable | none found
    rows: int = 0                 # rows changed (repaired) or taken out of training (quarantined, reverted)
    repair: str = ""              # the candidate chosen, with its formula
    test: str = ""                # what was compared with what
    unit: str = "σ"               # unit of before / after / threshold
    before: Optional[float] = None
    after: Optional[float] = None
    threshold: Optional[float] = None
    threshold_from: str = ""      # how the threshold was derived from this column
    reference: str = ""           # what the repaired values were compared against
    tried: list = field(default_factory=list)     # every candidate with its measured result
    days: list = field(default_factory=list)
    detail: str = ""              # the one line shown on the page

    @property
    def margin(self) -> Optional[float]:
        if self.after is None or self.threshold is None:
            return None
        return round(self.threshold - self.after, 3)

    def record(self) -> dict:
        d = asdict(self)
        d["margin"] = self.margin
        d["evidence_type"] = "DATA"
        for k in ("before", "after", "threshold"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 3)
        if d["after"] is not None and d["threshold"] is not None:   # the margin of the numbers SHOWN, so they add up
            d["margin"] = round(d["threshold"] - d["after"], 3)
        return d


class Ledger:
    """Every repair looked for, with its outcome. ``disabled``: repair ids a person reverted."""

    def __init__(self, disabled=()):
        self.disabled = frozenset(disabled or ())
        self.records: list[Repair] = []
        self.refusal: Optional[dict] = None

    def add(self, r: Repair) -> Repair:
        self.records.append(r)
        return r

    def none(self, defect: str, column: str = "", detail: str = "") -> None:
        self.add(Repair(f"{_slug(defect)}:{column}" if column else _slug(defect), defect, column, "none found",
                        detail=detail))

    def outcome(self, rid: str, passed: bool, failed: str = "quarantined") -> str:
        if passed and rid in self.disabled:
            return "reverted"
        return "repaired" if passed else failed

    def refuse(self, rule: str, count: int, detail: str) -> None:
        if self.refusal is None:
            self.refusal = {"rule": rule, "count": int(count), "detail": detail}

    def table(self) -> list[dict]:
        return [r.record() for r in self.records]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _days(t: pd.Series, mask) -> list[str]:
    return sorted({str(d.date()) for d in pd.to_datetime(t[mask]).dt.normalize()})


def _days_text(days: list[str]) -> str:
    return ", ".join(days[:4]) + (f" and {len(days) - 4} more" if len(days) > 4 else "")


def _quarantine(reasons: pd.Series, rows, reason: str) -> None:
    """Rows that leave training, with the reason (in place: the first reason recorded for a row is kept)."""
    rows = pd.Series(rows, index=reasons.index).fillna(False).astype(bool)
    reasons.loc[rows & reasons.isna()] = reason


def _to_source(m: ColumnMapping, canon: str, x):
    fn = TO_SOURCE.get(m.units.get(canon) or "")
    return fn(x) if fn else x


# --------------------------------------------------------------------------- the statistics
def robust_sigma(x) -> float:
    """1.4826 x MAD: the column's own unit of spread (the standard deviation, if MAD is zero)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    s = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    if not s > 0:
        s = float(np.std(x))
    return s if s > 0 else float("nan")


def _z_two_sided() -> float:
    from scipy.stats import norm
    return float(norm.ppf(1 - (1 - Q) / 2))


def neighbour_reference(v: pd.Series, t: pd.Series, exclude: pd.Series,
                        max_k: int = CFG.REPAIR_NEIGHBOUR_DAYS) -> tuple[pd.Series, pd.Series]:
    """Per row: the mean of the same column at the same time of day on the nearest unaffected day either side (one
    day away first, out to ``max_k``). Never the row's own day. Returns (reference, days away used)."""
    tt = pd.to_datetime(t)
    day = tt.dt.normalize()
    tod = ((tt - day).dt.total_seconds() // 60).astype(int).to_numpy()
    di = (day - day.min()).dt.days.to_numpy()
    tods = np.unique(tod)
    ti = np.searchsorted(tods, tod)
    a = np.full((int(di.max()) + 1, len(tods)), np.nan)
    vals = pd.to_numeric(v, errors="coerce").where(~exclude).to_numpy(float)
    g = pd.DataFrame({"d": di, "t": ti, "v": vals}).dropna().groupby(["d", "t"])["v"].median()
    if len(g):
        a[g.index.get_level_values(0), g.index.get_level_values(1)] = g.to_numpy()
    ref, used = np.full_like(a, np.nan), np.zeros(a.shape, int)
    for k in range(1, max_k + 1):
        up, dn = np.full_like(a, np.nan), np.full_like(a, np.nan)
        if k < len(a):
            up[k:], dn[:-k] = a[:-k], a[k:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = np.nanmean(np.stack([up, dn]), axis=0)
        fill = np.isnan(ref) & np.isfinite(r)
        ref[fill], used[fill] = r[fill], k
    return pd.Series(ref[di, ti], index=v.index), pd.Series(used[di, ti], index=v.index)


@dataclass
class Score:
    """One test: the suspect rows' distance from their reference, before and after each candidate, in units of the
    column's own spread; the threshold is the same distance's ``Q`` quantile over the column's unaffected rows."""
    before: float
    after: dict                 # candidate -> median distance after
    threshold: float
    n_reference: int
    n_tested: int

    @property
    def best(self) -> Optional[str]:
        ok = {k: v for k, v in self.after.items() if np.isfinite(v)}
        return min(ok, key=ok.get) if ok else None

    def passes(self, name: Optional[str] = None) -> bool:
        name = name or self.best
        return (name is not None and np.isfinite(self.threshold) and self.before > self.threshold
                and self.after[name] <= self.threshold)

    def tried(self) -> list[dict]:
        return [{"candidate": k, "after": round(float(v), 3) if np.isfinite(v) else None} for k, v in self.after.items()]


def deviation_score(resid_reference: pd.Series, resid_suspect: pd.Series,
                    resid_after: dict[str, pd.Series], center: bool = False) -> Optional[Score]:
    """Residuals are distances from the reference in the column's own unit. ``center``: subtract the unaffected rows'
    median first (for a ratio, whose reference is the distribution itself rather than a per-row value)."""
    rr = resid_reference.dropna()
    if len(rr) < 2 * MIN_ROWS:
        return None
    c = float(rr.median()) if center else 0.0
    s = robust_sigma(rr)
    if not np.isfinite(s):
        return None
    z_ref = ((rr - c) / s).abs()                  # the unaffected rows scored exactly as the suspect rows are
    thr = float(np.quantile(z_ref, Q))

    def med(x):
        x = ((x - c) / s).abs().dropna()
        return float(x.median()) if len(x) else float("nan")
    return Score(med(resid_suspect), {k: med(v) for k, v in resid_after.items()}, thr, int(len(rr)),
                 int(resid_suspect.notna().sum()))


def same_hour_score(v: pd.Series, t: pd.Series, suspect: pd.Series, candidates: dict[str, Callable],
                    valid: Optional[pd.Series] = None) -> tuple[Optional[Score], pd.Series]:
    """Each suspect value against the same hours on the nearest unaffected days; the column's unaffected rows against
    theirs give the spread and the threshold. ``valid``: the rows scored (power and irradiance: sunlit rows only, or
    the exact zeros of every night collapse the spread)."""
    v = pd.to_numeric(v, errors="coerce")
    ref, used = neighbour_reference(v, t, suspect | v.isna())
    resid = v - ref
    keep = resid.notna() if valid is None else resid.notna() & valid
    clean = ~suspect & keep
    s = suspect & keep
    sc = deviation_score(resid[clean], resid[s], {k: fn(v[s]) - ref[s] for k, fn in candidates.items()})
    return sc, used.where(s)


def _reference_days(t: pd.Series, used: pd.Series) -> str:
    """'11 and 13 March': the unaffected days the suspect rows were compared with."""
    tt = pd.to_datetime(t)
    out = set()
    for i in used.dropna().index:
        k = int(used[i])
        if k:
            d = tt[i].normalize()
            out |= {d - pd.Timedelta(days=k), d + pd.Timedelta(days=k)}
    present = set(tt.dt.normalize())
    days = sorted(d for d in out if d in present)
    return ", ".join(str(d.date()) for d in days[:6]) + (" ..." if len(days) > 6 else "")


def _not_confirmed(led: Ledger, defect: str, column: str, sc: Optional["Score"], what: str) -> bool:
    """The screen flagged rows, but on the test's own statistic they already sit inside the column's distribution:
    the data does not confirm a defect, so nothing is repaired and nothing is quarantined."""
    if sc is None or not np.isfinite(sc.before) or sc.before > sc.threshold:
        return False
    led.none(defect, column, f"{what} were screened, but they already sit {sc.before:.2f} σ from their reference "
                             f"(threshold {sc.threshold:.2f} σ): not a defect")
    return True


def _no_majority(n_suspect: int, n_clean: int) -> bool:
    """Two scales held by near-equal shares: neither is a reference for the other. Under a 50/50 split the difference
    of the two counts has standard deviation sqrt(n); the unaffected share must exceed that band at the same
    confidence as every repair test."""
    n = n_suspect + n_clean
    return n_clean - n_suspect <= _z_two_sided() * np.sqrt(n)


# --------------------------------------------------------------------------- phase 1 (raw, before mapping)
def header_rows(df: pd.DataFrame, led: Ledger, quarantine) -> pd.Series:
    """Rows that repeat the header mid-file. Test: every non-null cell equals its own column's name."""
    names = {c: str(c).strip().lower() for c in df.columns}
    eq = pd.DataFrame({c: df[c].notna() & df[c].astype(str).str.strip().str.lower().eq(names[c]) for c in df.columns},
                      index=df.index)
    nn = df.notna().sum(axis=1)
    hits = eq.sum(axis=1)
    cand = hits >= 2
    if not cand.any():
        led.none(HEADER)
        return pd.Series(False, index=df.index)
    passed = cand & (hits == nn)
    rid = "header_rows"
    n = int(passed.sum())
    if n:
        out = led.outcome(rid, True)
        detail = (f"{n} rows repeat the header text in every filled cell: "
                  + ("dropped (kept in the quarantine with this reason)" if out == "repaired" else
                     "reverted: left in place, their text cells are nulled and their timestamps quarantined"))
    else:
        out, n = "quarantined", int(cand.sum())
        detail = f"{n} rows partly match the header: not dropped; their text cells are nulled"
    led.add(Repair(rid, HEADER, "(whole row)", out, n, "drop the row", "every non-null cell equals its column's name",
                   "cells", reference="the header row", detail=detail))
    if out == "repaired":
        quarantine(df.loc[passed], "repeated header row")
        return passed
    return pd.Series(False, index=df.index)


DEC = re.compile(r"^[-+]?\d+,\d+([eE][-+]?\d+)?$")                    # 12,5 and 1,2e-05
EU = re.compile(r"^[-+]?\d{1,3}(\.\d{3})+,\d+$")
THOUSANDS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$")


def decimal_comma(col: str, txt: pd.Series, led: Ledger) -> Optional[pd.Series]:
    """Text numbers written with a decimal comma. Returns the parsed values for the comma cells (index of ``txt``),
    or None when there are none or the comma is a thousands separator.

    Hypotheses: decimal comma (``12,5`` = 12.5; ``1.234,5`` = 1234.5) or thousands separator (``1,234`` = 1234).
    Test: the reading must make the cells numbers (a group of other than three digits cannot be a thousands group)
    and, when the column has plain numbers too, put them inside the column's own distribution."""
    has = txt.str.contains(",", regex=False)
    if not has.any():
        return None
    cells = txt[has]
    dec_ok = cells.str.match(DEC) | cells.str.match(EU)
    thou_ok = cells.str.match(THOUSANDS)
    if not dec_ok.all():                   # thousands separators (or a mix): the existing coercion handles them
        return None
    as_dec = pd.to_numeric(cells.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    as_thou = pd.to_numeric(cells.str.replace(",", "", regex=False), errors="coerce")
    plain = pd.to_numeric(txt[~has], errors="coerce").dropna()
    rid = f"decimal_comma:{col}"
    sc = None
    # plain numbers with no spread (e.g. only the exact zeros of night) cannot score a reading: the group rule decides
    if len(plain) >= 2 * MIN_ROWS and robust_sigma(plain - float(plain.median())) > 0:
        med = float(plain.median())
        sc = deviation_score(plain - med, as_dec - med, {"decimal comma": as_dec - med,
                                                         "thousands separator": as_thou - med}, center=False)
    if sc is not None:
        dec_in = sc.after["decimal comma"] <= sc.threshold
        thou_in = sc.after["thousands separator"] <= sc.threshold
        only = not thou_ok.all()
        passed = dec_in and (only or not thou_in)
        why = (f"read as decimals they sit {sc.after['decimal comma']:.2f} σ from the column's plain numbers, as "
               f"thousands {sc.after['thousands separator']:.2f} σ (pass ≤ {sc.threshold:.2f} σ)")
        before, after, thr = sc.after["thousands separator"], sc.after["decimal comma"], sc.threshold
    else:
        passed = not thou_ok.all()          # the only numeric reading: a 1- or 2-digit group is never a thousands group
        why = ("no comma group has three digits, so a thousands reading is impossible: the decimal reading is the only "
               "one that makes them numbers" if passed else
               "every group has three digits and the column has no plain numbers to test against: ambiguous")
        before = after = thr = None
    out = led.outcome(rid, passed)
    led.add(Repair(rid, DECIMAL, col, out, int(len(cells)), "reparse: ',' as the decimal point", "column becomes "
                   "numeric and its range matches the column's plain numbers", "σ", before, after, thr,
                   f"{Q:.0%} of the column's plain numbers from their median" if sc else "",
                   "the column's plain numbers" if sc else "", sc.tried() if sc else [], [],
                   f"{col} — {len(cells)} values written with a decimal comma. "
                   + ("Reparsed with ',' as the decimal point: " if out == "repaired" else "Not reparsed (nulled): ")
                   + why))
    return as_dec if out == "repaired" else pd.Series(np.nan, index=cells.index)


# --------------------------------------------------------------------------- phase 2: timestamps
def daily_centroid(t: pd.Series, g: pd.Series) -> pd.Series:
    """Per COMPLETE day: the irradiance-weighted time of day (hours), solar noon as the clock records it. A day with a
    gap (a logger that starts at noon) would pull the centroid by hours, so only days whose count of sunlit rows
    reaches 0.9 of the most in their own month are used (the completeness rule of the location ladder's clear days)."""
    tt = pd.to_datetime(t)
    day = tt.dt.normalize()
    ang = 2 * np.pi * (tt - day).dt.total_seconds() / 86400.0
    from src.config import CFG
    w = pd.to_numeric(g, errors="coerce").clip(lower=0).fillna(0)
    # sunlit = at or above the night threshold: a sensor's night-time noise (tenths of a W/m²) is not sun, and counting
    # it makes every quiet night look like extra daylight, so too few days pass the completeness rule
    n = (w >= CFG.NIGHT_IRRADIANCE_W).groupby(day).sum()
    full = n >= 0.9 * n.groupby(n.index.to_period("M")).transform("max")
    sw = w.groupby(day).sum()
    # a CIRCULAR mean: a clock far from local time (UTC in the Americas) carries the afternoon past midnight
    c = np.arctan2((w * np.sin(ang)).groupby(day).sum(), (w * np.cos(ang)).groupby(day).sum()) % (2 * np.pi)
    c = (c * 24 / (2 * np.pi))[(n >= 3) & (sw > 0) & full].dropna()
    if len(c):
        mid = float(np.degrees(np.arctan2(np.sin(c * np.pi / 12).mean(), np.cos(c * np.pi / 12).mean())) / 15 % 24)
        c = mid + ((c - mid + 12) % 24 - 12)               # unwrapped around the file's own mean solar noon
    return c


def daily_midpoint(t: pd.Series, g: pd.Series) -> pd.Series:
    """Per COMPLETE day: the midpoint (hours, on the clock) of the first and last sunlit rows, solar noon as the clock
    records it. Unlike the irradiance-weighted centroid, it does not move when one half of the day is cloudier (in
    Colorado in May the afternoon storms pulled the centroid 10 to 20 min early): it reads only when the sun clears
    the night threshold. The day runs between the clock's own solar midnights (from the circular centroid), so a
    clock in UTC, whose sunlit hours cross its midnight, is not split; completeness as :func:`daily_centroid`."""
    from src.config import CFG
    tt = pd.to_datetime(t)
    w = pd.to_numeric(g, errors="coerce").fillna(0)
    sun = w >= CFG.NIGHT_IRRADIANCE_W
    if not sun.any():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    ang = 2 * np.pi * (tt - tt.dt.normalize()).dt.total_seconds() / 86400.0
    wc = w.clip(lower=0)
    noon = float(np.degrees(np.arctan2((wc * np.sin(ang)).sum(), (wc * np.cos(ang)).sum())) / 15 % 24)
    m = (noon + 12.0) % 24.0                               # solar midnight on this clock (hours)
    u = tt - pd.Timedelta(hours=m)
    day = u.dt.normalize()
    hh = (u - day).dt.total_seconds() / 3600.0
    n = sun.groupby(day).sum()
    full = n >= 0.9 * n.groupby(n.index.to_period("M")).transform("max")
    # the crossing of the threshold is INTERPOLATED between the last dark and the first sunlit row (and the last sunlit
    # and the next dark one): at an hourly step the rows alone would quantise each crossing to the hour
    thr = CFG.NIGHT_IRRADIANCE_W
    order = np.argsort(tt.to_numpy(), kind="stable")
    hv, wv, sv, dv = hh.to_numpy()[order], w.to_numpy(float)[order], sun.to_numpy()[order], day.to_numpy()[order]
    up = np.flatnonzero(sv[1:] & ~sv[:-1] & (dv[1:] == dv[:-1])) + 1        # first sunlit row after a dark one
    dn = np.flatnonzero(sv[:-1] & ~sv[1:] & (dv[1:] == dv[:-1]))            # last sunlit row before a dark one

    def cross(i0, i1):
        f = np.clip((thr - wv[i0]) / np.where(wv[i1] != wv[i0], wv[i1] - wv[i0], np.nan), 0, 1)
        return hv[i0] + f * (hv[i1] - hv[i0])
    first = pd.Series(cross(up - 1, up), index=dv[up]).groupby(level=0).min()
    last = pd.Series(cross(dn, dn + 1), index=dv[dn]).groupby(level=0).max()
    mid = ((first + last) / 2.0 + m).dropna()
    mid = mid[(n.reindex(mid.index) >= 3) & full.reindex(mid.index).fillna(False)]
    # dated by the CLOCK's calendar day of its solar noon (the equation of time reads the date). ``mid`` counts hours
    # from the start of the shifted day, so it can pass 24 when solar midnight sits just before the clock's midnight:
    # adding it whole (not mod 24) keeps the date on the noon's own day
    mid.index = (mid.index + pd.to_timedelta(mid.to_numpy(), unit="h")).normalize()
    return mid


def solar_noon_detrended(c: pd.Series) -> pd.Series:
    """The clock's solar noon plus the equation of time: constant under one clock (longitude and zone fix it), so
    whatever moves it is the clock."""
    import pvlib
    eot = pvlib.solarposition.equation_of_time_spencer71(c.index.dayofyear.to_numpy())
    return c + np.asarray(eot, float) / 60.0


def _ahead_days(c: pd.Series, tol: float) -> tuple[pd.Series, float]:
    """Each complete day's detrended solar noon read on the file's own one-hour lattice: a day sits on a level when it is
    within ``tol`` hours of it. The two most-held adjacent levels are the clock and the clock an hour ahead (the upper
    one). Days on neither are not classified (cloud, a mid-day transition). Returns (state: 1 ahead, 0 on the clock,
    NaN not classified; base level).

    Per day, not windowed medians: a window wider than a run blurs its edges and hides its return step."""
    frac = float(np.angle(np.exp(2j * np.pi * c.to_numpy()).mean()) / (2 * np.pi))   # circular mean, hours mod 1
    lvl = np.round(c.to_numpy() - frac)
    on = np.abs(c.to_numpy() - frac - lvl) <= tol
    counts = pd.Series(lvl[on]).value_counts()
    if counts.empty:
        return pd.Series(np.nan, index=c.index), frac
    top = float(counts.index[0])
    lo = top - 1 if counts.get(top - 1, 0) > counts.get(top + 1, 0) else top
    state = pd.Series(np.where(on & (lvl == lo + 1), 1.0, np.where(on & (lvl == lo), 0.0, np.nan)), index=c.index)
    return state, frac + lo


def _clock_jumps(t: pd.Series, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Positions, in the order the rows came, of the first row after the clock jumped an hour AHEAD (the step from the
    row before is an hour longer than a whole number of sampling intervals), of the first row back on time (an hour
    shorter), and of the first row after any gap of an hour or more (a clock can step back while the logger is off,
    and the step then hides in the gap). A row repeating the whole row before (a double write) is skipped; one at the
    same time that differs in any column (night zeros alike, another column not) is the overlap of a clock stepping
    back. The last value: the rows came in time order, apart from those back steps."""
    tv = pd.to_datetime(t).to_numpy()
    none = np.array([], int)
    if len(tv) < 3:
        return none, none, none, True
    d = np.diff(tv).astype("timedelta64[s]").astype(float)
    same = (d == 0) & frame.reset_index(drop=True).pipe(lambda f: f.eq(f.shift()) | (f.isna() & f.shift().isna())
                                                         ).all(axis=1).to_numpy()[1:]
    pos = d[~same & (d > 0)]
    if not len(pos):
        return none, none, none, True
    step, hour = float(pd.Series(pos).mode().iloc[0]), 3600.0
    eps = min(60.0, step / 4)

    def whole(x):
        k = np.round(x / step)
        return (k >= 1) & (np.abs(x - k * step) <= eps)
    up = np.flatnonzero(~same & (d >= step + hour - eps) & whole(d - hour)) + 1
    back_step = ~same & (d < step - eps) & whole(d + hour)
    back = np.flatnonzero(back_step) + 1
    gap = np.flatnonzero(d >= step + hour - eps) + 1
    ordered = not (~same & (d < 0) & ~back_step).any()
    return up, back, gap, ordered


def _noon_gap(tt: pd.Series, g: pd.Series, base: float) -> Optional[float]:
    """Median distance (h) of these rows' days' detrended solar noon from the clock's level; None without a sunlit day."""
    c = solar_noon_detrended(daily_midpoint(tt, g))
    return float(np.abs((c - base + 12) % 24 - 12).median()) if len(c) else None


def _ahead_rows(t: pd.Series, g: pd.Series, c: pd.Series, ahead: pd.Series, base: float,
                frame: Optional[pd.DataFrame] = None) -> tuple[pd.Series, list, int]:
    """The rows of each run of ahead days, to the row. Between the last day on the clock and the first day ahead (and
    back) the boundary is the one row where the logger's own row order shows the clock jump an hour; with no step back
    at all, the one data gap of an hour or more the step can have hidden in (the logger was off when its clock was
    reset); with no such row, or more than one, the span is the ahead days themselves (narrow, never wide). Rows that
    came out of time order are read in time order instead (see below). Each row-level edge must IMPROVE the
    solar-noon fit of the day it touches when shifted back, or the edge falls back to whole ahead days.
    Returns (rows, transitions [(date, ±1)], edges narrowed)."""
    tt = pd.to_datetime(t)
    day = tt.dt.normalize()
    frame = g.to_frame() if frame is None else frame
    up, back, gap, ordered = _clock_jumps(t, frame)
    if ordered:
        # a boundary is a row position in the logger's own order: (key of the first row past it, that row's day)
        key = pd.Series(np.arange(len(t)), index=t.index)
        up, back, gap = ([(i, day.iloc[i]) for i in ix] for ix in (up, back, gap))
    else:
        # rows out of time order: the order says nothing about the clock, so the boundaries are read off the
        # time-sorted rows. Start: the missing hour. End: the first time held by two DIFFERENT rows (the hour the clock
        # repeated; those rows stay unshifted, as which copy was ahead cannot be told) or, with none, a gap the step
        # hid in
        key = tt
        ts = tt.sort_values(kind="stable")
        up, _, gap, _ = _clock_jumps(ts, frame.loc[ts.index])
        up, gap = ([(ts.iloc[i], ts.iloc[i].normalize()) for i in ix] for ix in (up, gap))
        held = frame.assign(_t=tt.to_numpy()).drop_duplicates()["_t"].value_counts()
        back = [(x, x.normalize()) for x in sorted(held.index[held > 1])]
    sun = pd.to_numeric(g, errors="coerce").fillna(0) >= CFG.NIGHT_IRRADIANCE_W
    state = ahead.dropna()                     # classified days only: an unclassified day belongs to neither side
    cls = state.index.to_series()
    runs = (state != state.shift()).cumsum()
    rows = pd.Series(False, index=t.index)
    breaks, narrowed = [], 0
    for _, r in state[state == 1].groupby(runs[state == 1]):
        a0, a1 = r.index[0], r.index[-1]
        prev, nxt = cls[cls < a0], cls[cls > a1]
        p, n = (prev.iloc[-1] if len(prev) else None), (nxt.iloc[0] if len(nxt) else None)
        whole_days = (day >= a0) & (day <= a1)
        if p is None:
            start = pd.Series(True, index=t.index)
        else:
            k = [x for x, d in up if p < d <= a0]
            start = key >= k[0] if len(k) == 1 else day >= a0
        if n is None:
            end = pd.Series(True, index=t.index)
        else:
            k = [x for x, d in back if a1 <= d <= n]
            # time-sorted rows: the clock's repeated hour holds one time per sample, all within that hour
            one = len(k) == 1 or (not ordered and len(k) > 1 and k[-1] - k[0] < pd.Timedelta(hours=1))
            hidden = [x for x, d in gap if a1 <= d <= n] if not k else []
            end = key < k[0] if one else key < hidden[0] if len(hidden) == 1 else day <= a1
        span = start & end
        # the solar-geometry check on each side: rows the row-level edge added beyond the whole ahead days must
        # bring their day's solar noon closer to the clock's level when shifted back
        extra = span & ~whole_days
        if extra.any():
            tn = tt.where(~span, tt - pd.Timedelta(hours=1))
            touched = tn[extra & sun].dt.normalize().unique()
            for d in touched:
                on_day = (tn.dt.normalize() == d) | (day == d)
                b, a = _noon_gap(tt[on_day], g[on_day], base), _noon_gap(tn[on_day], g[on_day], base)
                if b is not None and a is not None and not a < b:
                    span, narrowed = whole_days, narrowed + 1
                    break
        rows |= span
        if not span.any():
            continue
        # transitions dated by the rows: the day the first shifted row belongs to, the day of the first row after
        if p is not None:
            breaks.append(((tt[span].min() - pd.Timedelta(hours=1)).normalize(), 1))
        if n is not None:
            later = tt[~span & (tt > tt[span].max() - pd.Timedelta(hours=1))]
            breaks.append((later.min().normalize() if len(later) else a1 + pd.Timedelta(days=1), -1))
    return rows, breaks, narrowed


def daylight_saving(df: pd.DataFrame, t: pd.Series, g: pd.Series, led: Ledger, tcol: str
                    ) -> tuple[pd.Series, pd.Series]:
    """A one-hour step in the clock time of solar noon that later steps back (or runs to the end of the file).

    Screen: a step of one hour between the medians of ``REPAIR_STEP_WINDOW_DAYS`` complete days either side.
    Repair: shift the span recorded an hour ahead back by exactly one hour.
    Test (not the screen again): solar noon on the clock, with the equation of time removed, is constant under one
    clock. The shifted span's days must sit inside the unaffected days' own distribution of it, where before the shift
    they sat outside."""
    w = CFG.REPAIR_STEP_WINDOW_DAYS
    # the sunrise/sunset midpoint, not the irradiance centroid: a cloudier half of the day moves the centroid by up to
    # an hour, which buried a real one-hour step in the reference days' spread (the suite's 61-day file)
    c = solar_noon_detrended(daily_midpoint(t, g)) if len(t) else pd.Series(dtype=float)
    none = pd.Series(False, index=t.index)
    if len(c) < 2 * w + 1:
        led.add(Repair(_slug(DST), DST, tcol, "not testable", detail=f"cannot be tested: a one-hour step needs {w} "
                       f"complete days with sun on EACH side ({2 * w + 1} in all, CONFIG REPAIR_STEP_WINDOW_DAYS); the "
                       f"file has {len(c)}. A daylight-saving change in this record would go undetected: not checked, "
                       "not passed"))
        return t, none
    sig = robust_sigma(np.diff(c.to_numpy())) / np.sqrt(2)
    tol = _z_two_sided() * float(np.hypot(sig, CFG.CLOCK_SYSTEMATIC_H))   # one day's noon: its own spread + floor
    state, base = _ahead_days(c, tol)
    ahead, on_clock = state == 1, state == 0
    tt = pd.to_datetime(t)
    if not ahead.any() or not on_clock.any():
        n_all = int(tt.dt.normalize().nunique())
        led.none(DST, tcol, f"solar noon on the clock (equation of time removed) of all {len(c)} complete days sits on "
                            f"one level (day-to-day spread {60 * sig:.1f} min): no day is one hour ahead of the others. "
                            f"Days that are not complete (often the first or last day of the file, and days with gaps) "
                            f"cannot be tested: {n_all - len(c)} of {n_all} days")
        return t, none
    rows, breaks, narrowed = _ahead_rows(t, g, c, state, base, df)
    # the shift must not land a row on a time another, unshifted row already holds: such a row was never ahead
    tn = tt.where(~rows, tt - pd.Timedelta(hours=1))
    collide = rows & tn.isin(set(tt[~rows]))
    rows = rows & ~collide
    first, last = tn[rows].min().normalize(), tn[rows].max().normalize()
    sc = deviation_score(c[on_clock], c[ahead], {"shift −1 h": c[ahead] - 1.0}, center=True)
    dates = ", ".join(f"{b.date()} ({'+' if s > 0 else '−'}1 h)" for b, s in breaks)
    if narrowed or collide.any():
        notes = []
        if narrowed:
            notes.append(f"{narrowed} boundary moved to whole ahead days: the row-level shift did not improve the "
                         "solar-noon fit")
        if collide.any():
            notes.append(f"{int(collide.sum())} rows not shifted: shifted back they would land on another row's time")
        dates += " (" + "; ".join(notes) + ")"
    if sc is None:
        led.add(Repair(_slug(DST), DST, tcol, "not testable", detail=f"step at {dates}, but too few unaffected "
                       "complete days to test a shift against"))
        return t, none
    if _not_confirmed(led, DST, tcol, sc, f"days after a step at {dates}"):
        return t, none
    rid = f"daylight_saving:{tcol}"
    out = led.outcome(rid, sc.passes("shift −1 h"))
    n_days = int(tn[rows].dt.normalize().nunique())
    after = sc.after["shift −1 h"]
    led.add(Repair(rid, DST, tcol, out, int(rows.sum()), "shift the span recorded one hour ahead back by 1 h",
                   "solar noon on the clock (equation of time removed) of the span's days against the unaffected "
                   "days'", "σ", sc.before, after, sc.threshold, f"{Q:.0%} of the unaffected complete days' own "
                   f"distance from their median ({sc.n_reference} days)", f"transitions {dates}", sc.tried(),
                   [str(first.date()), str(last.date())],
                   f"{tcol} — solar noon steps by one hour at {dates}: {int(rows.sum())} rows on {n_days} days, "
                   f"{first.date()} to {last.date()}, were recorded an hour ahead. "
                   + ("Shifted back 1 h: " if out == "repaired" else "Not shifted (quarantined): " if
                      out == "quarantined" else "Reverted: not shifted, quarantined; shifted, ")
                   + f"their solar noon sits {after:.2f} σ from the unaffected days' (before {sc.before:.1f} σ; pass ≤ "
                   f"{sc.threshold:.2f} σ)."))
    if out == "repaired":
        return t.where(~rows, t - pd.Timedelta(hours=1)), none
    return t, rows


def clock_offset(raw: pd.DataFrame, t: pd.Series, g: pd.Series, tz_aware: bool, led: Ledger, tcol: str
                 ) -> tuple[pd.Series, Optional[float]]:
    """The clock against computed solar noon at the coordinates STATED in the file. Without stated coordinates the
    location ladder fits a clock longitude from this same timing, so an offset cannot be told from longitude (and is
    absorbed, harmlessly): not testable.

    Repair: the offset rounded to the quarter hour (every time zone is a multiple of 15 min). Test: after it, the
    median gap between the clock's solar noon and the computed one is inside its own standard error. Timestamps that
    carried a time zone are SHIFTED (a clock error); naive ones keep their values and the offset is recorded as the
    file's UTC offset, which the solar-geometry checks then use."""
    from src.ingestion.ladders import LAT_ALIASES, LON_ALIASES, _const
    lat, lon = _const(raw, LAT_ALIASES), _const(raw, LON_ALIASES)
    if lat is None or lon is None:
        led.add(Repair(_slug(CLOCK), CLOCK, tcol, "not testable", detail="no stated coordinates: the location ladder "
                       "fits a clock longitude from the same timing, so an offset is absorbed into it, not tested"))
        return t, None
    import pvlib
    c = daily_midpoint(t, g)                 # the sunrise/sunset midpoint: unmoved by a cloudier half of the day
    if len(c) < 2 * MIN_ROWS:
        led.add(Repair(_slug(CLOCK), CLOCK, tcol, "not testable", detail=f"{len(c)} days with sun"))
        return t, None
    eot = pvlib.solarposition.equation_of_time_spencer71(c.index.dayofyear.to_numpy())
    noon_utc = 12.0 - lon / 15.0 - np.asarray(eot) / 60.0
    resid = (c.to_numpy() - noon_utc + 12.0) % 24.0 - 12.0         # (-12, 12]: a clock far from UTC wraps
    off = float(np.median(resid))
    se = 1.2533 * robust_sigma(resid) / np.sqrt(len(resid))
    se = float(np.hypot(se, CFG.CLOCK_SYSTEMATIC_H))      # plus the systematic floor (config): never minutes-precise
    z = _z_two_sided()
    if abs(off) <= z * se:
        led.none(CLOCK, tcol, f"solar noon on the clock is {60 * off:+.1f} min from the computed UTC noon at "
                              f"({lat:g}, {lon:g}): inside its own standard error")
        return t, (0.0 if not tz_aware else None)
    cand = round(off * 4) / 4
    after = abs(float(np.median(resid - cand))) / se
    before = abs(off) / se
    passed = after <= z
    rid = f"clock_offset:{tcol}"
    out = led.outcome(rid, passed, failed="reported")
    what = (f"shift the timestamps by {-cand:+g} h (a clock error against the stated time zone)" if tz_aware else
            f"record the clock as UTC{cand:+g} h (timestamps unchanged; the solar-geometry checks use it)")
    led.add(Repair(rid, CLOCK, tcol, out, int(len(t)) if (out == "repaired" and tz_aware) else 0, what,
                   "median gap between the clock's solar noon and the computed solar noon at the stated coordinates",
                   "SE", before, after, z, f"{Q:.0%} two-sided bound on the median over {len(resid)} days, from the "
                   "column's own day-to-day spread", f"computed solar noon at ({lat:g}, {lon:g})",
                   [{"candidate": f"{cand:+g} h", "after": round(after, 3)}], [],
                   f"{tcol} — solar noon on the clock sits {60 * off:+.0f} min from the computed solar noon at "
                   f"({lat:g}, {lon:g}). " + (f"{what[0].upper()}{what[1:]}; " if out == "repaired" else
                                              f"The nearest quarter hour ({cand:+g} h) does not explain it: not "
                                              "applied; ") + f"the gap falls from {before:.1f} to {after:.1f} standard "
                   f"errors (pass ≤ {z:.2f})."))
    if out != "repaired":
        return t, None
    if tz_aware:
        return t - pd.Timedelta(hours=cand), None
    return t, cand


# --------------------------------------------------------------------------- phase 2: values
def _sunlit(can: pd.DataFrame) -> pd.Series:
    """Rows where the sun is clearly up by EITHER column's own reckoning (a mis-scaled column cannot hide the sun)."""
    g, p = can[IRRADIANCE], can[POWER]
    by_g = g >= CFG.SUNLIT_W
    p_sun = p[by_g & (p > 0)]
    by_p = (p >= float(p_sun.quantile(0.05))) if len(p_sun) >= MIN_ROWS else pd.Series(False, index=can.index)
    return by_g | by_p


def cumulative_energy(df, t, can, m, led: Ledger) -> None:
    """A power column that never falls is an energy meter: a PV power record falls at least once every evening.
    Repair: difference successive rows over their interval (Wh -> W, kWh -> kW). Test: the differenced series follows
    irradiance — its correlation with irradiance must exceed the original's and its own null band (z / sqrt(n))."""
    src = m.columns[POWER]
    p = can[POWER]
    days = int(pd.to_datetime(t).dt.normalize().nunique())
    falls, rises = int((p.diff() < 0).sum()), int((p.diff() > 0).sum())
    if days < 2 or falls >= days or rises < days:      # a meter never falls AND climbs on every producing day
        led.none(CUMULATIVE, src, f"the column falls {falls} and rises {rises} times over {days} days: not a meter")
        return
    dt_h = pd.to_datetime(t).diff().dt.total_seconds() / 3600.0
    new = (p.diff() / dt_h).where(dt_h > 0)
    g = can[IRRADIANCE]
    ok = new.notna() & g.notna()
    r_before = float(np.corrcoef(p[ok], g[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    r_after = float(np.corrcoef(new[ok], g[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    band = _z_two_sided() / np.sqrt(max(int(ok.sum()), 1))
    passed = np.isfinite(r_after) and r_after > max(band, r_before)
    rid = f"cumulative_energy:{src}"
    out = led.outcome(rid, passed, failed="refused")
    led.add(Repair(rid, CUMULATIVE, src, out, int(len(p)), "difference successive rows over their interval",
                   "correlation of the series with irradiance", "r", r_before, r_after, band,
                   f"{Q:.0%} null band z / sqrt(n) over {int(ok.sum())} rows, and above the original's r", "irradiance",
                   [{"candidate": "dE / dt", "after": round(r_after, 3)}], [],
                   f"{src} — never falls over {days} days ({falls} decreases): a cumulative meter. "
                   + ("Differenced to mean power per interval; " if out == "repaired" else "Not differenced; ")
                   + f"correlation with irradiance {r_before:.2f} before, {r_after:.2f} after (pass > {band:.2f})."))
    if out == "repaired":
        df[src] = _to_source(m, POWER, new).to_numpy()
        can[POWER] = new
    elif out == "refused":
        led.refuse("No power or energy column", len(p), f"'{src}' is a cumulative meter and differencing it does not "
                   "follow irradiance: the power field is unusable. Fix: export instantaneous power")


def sign_flip(df, t, can, m, led: Ledger, quarantine: pd.Series) -> None:
    """Negative values whose MAGNITUDES already match the column's ratio to the other quantity. Repair: negate.
    Test: |value|'s log ratio to the other column, against the unaffected rows' log ratio."""
    p, g = can[POWER], can[IRRADIANCE]
    ok = (p > 0) & (g > 0) & _sunlit(can)
    lr = np.log10(p.where(ok) / g.where(ok))
    for col, suspect in ((POWER, (p < 0) & (g >= CFG.SUNLIT_W)),
                         (IRRADIANCE, (g < PH.IRRADIANCE_LB_PHYSICAL) & (p > 0) & _sunlit(can))):
        src = m.columns[col]
        n = int(suspect.sum())
        if not n:
            led.none(SIGN, src)
            continue
        flipped = np.log10((p.abs() / g.abs()).where(suspect))
        sc = deviation_score(lr[ok], flipped[suspect], {"negate": flipped[suspect]}, center=True)
        rid = f"sign_flip:{src}"
        if n < MIN_ROWS or sc is None:
            led.add(Repair(rid, SIGN, src, "quarantined", n, "negate", detail=(
                f"{src} — {n} negative values under sun: fewer than {MIN_ROWS} rows cannot show a systematic flip, so "
                "they are left to the physics-bounds flag (out of training)") if n < MIN_ROWS else
                f"{src} — {n} negative values: too few unaffected rows to test against"))
            continue
        # a negative reading under sun is already impossible; the test is only whether the magnitudes match
        passed = sc.after["negate"] <= sc.threshold
        out = led.outcome(rid, passed)
        led.add(Repair(rid, SIGN, src, out, n, "negate", "|value| as a power/irradiance log ratio against the "
                       "unaffected rows' ratio", "σ", None, sc.after["negate"], sc.threshold,
                       f"{Q:.0%} of the column's unaffected rows from their median ratio", "the unaffected rows' "
                       "power/irradiance ratio", sc.tried(), _days(t, suspect),
                       f"{src} — {n} negative values with magnitudes "
                       + ("that match the column: negated; " if out == "repaired" else "tested and not negated "
                          "(left to the physics-bounds flag); ")
                       + f"their ratio sits {sc.after['negate']:.2f} σ from the unaffected rows' (pass ≤ "
                       f"{sc.threshold:.2f} σ)."))
        if out == "repaired":                # the dim rows of the same span are flipped too (nearest screened row)
            span = _spread_to_runs(suspect, ok, t) & (can[col] < 0)
            df.loc[span, src] = -df.loc[span, src]
            can.loc[span, col] = -can.loc[span, col]


SCALE_CANDIDATES = {POWER: (3, -3, 6, -6), IRRADIANCE: (3, -3)}


def _spread_to_runs(core: pd.Series, clean: pd.Series, t: pd.Series) -> pd.Series:
    """Rows too dim to be screened (dawn, dusk, night) take the scale of the NEAREST screened row in time: the
    low-light rows of a day logged in kW are in kW as well, and a night row sits with whichever day is closer."""
    tt = pd.to_datetime(t)
    order = np.argsort(tt.to_numpy(), kind="stable")
    lab = pd.Series(np.where(core, 1.0, np.where(clean, 0.0, np.nan)), index=core.index).iloc[order]
    ts = pd.Series(tt.to_numpy()[order], index=lab.index)
    seen = ts.where(lab.notna())
    prev_lab, next_lab = lab.ffill(), lab.bfill()
    prev_gap, next_gap = ts - seen.ffill(), seen.bfill() - ts
    use_next = next_gap.notna() & (prev_gap.isna() | (next_gap < prev_gap))
    label = prev_lab.where(~use_next, next_lab)
    return ((label == 1).reindex(core.index).fillna(False) | core).astype(bool)


def _unknown_scale(core: pd.Series, clean: pd.Series, t: pd.Series) -> pd.Series:
    """Rows whose scale cannot be told: every row of a calendar day with NO screened row (too dim all day) that lies
    between a day of the second scale and a day of the first. Nearest-row labelling would hand such a day the scale of
    whichever neighbour is closer in time, a guess; its rows are quarantined instead. Between two days of the same
    scale the day takes that scale (nothing differs to guess about)."""
    day = pd.to_datetime(t).dt.normalize()
    days = pd.Index(sorted(day.unique()))
    lab = pd.Series(np.nan, index=days)
    lab[lab.index.isin(day[clean].unique())] = 0.0
    lab[lab.index.isin(day[core].unique())] = 1.0          # a day holding any second-scale row belongs to that run
    unknown_days = lab.index[lab.isna() & (lab.ffill() != lab.bfill()) & lab.ffill().notna() & lab.bfill().notna()]
    return day.isin(unknown_days).fillna(False).astype(bool)


def mixed_scale(df, t, can, m, led: Ledger, quarantine: pd.Series) -> None:
    """A subset of rows on a second scale (W/kW/MW, W/m²/kW/m²): the power/irradiance ratio of those rows sits two
    or more decades from the rest.

    Candidates: the minority subset of POWER x 10^±3 or ±6, or of IRRADIANCE x 10^±3. The ratio alone cannot say
    which column moved, so each candidate must pass TWO tests: the ratio returns inside the unaffected rows'
    distribution (PR returns to the rest of the file's), AND the repaired column's own continuity is restored (its
    values against the same hours on the nearest unaffected days), where before the repair it was broken."""
    p, g = can[POWER], can[IRRADIANCE]
    ok = (p > 0) & (g > 0) & _sunlit(can)
    lr = np.log10(p.where(ok) / g.where(ok))
    if ok.sum() < 2 * MIN_ROWS:
        led.add(Repair(_slug(MIXED_SCALE), MIXED_SCALE, "", "not testable", detail="too few sunlit rows"))
        return
    med = float(lr[ok].median())
    core = ok & ((lr - med).abs() >= 2)
    n = int(core.sum())
    if not (n >= MIN_ROWS or (n and n >= CFG.MIXED_SHARE * int(ok.sum()))):
        led.none(MIXED_SCALE, m.columns[POWER], "no rows two or more decades off the column's power/irradiance ratio")
        return
    clean = ok & ~core
    unknown = _unknown_scale(core, clean, t)
    span = _spread_to_runs(core, clean, t) & ~unknown
    days = _days(t, core)
    off = float((lr[core] - med).median())
    day = pd.to_datetime(t).dt.normalize()
    core_days, clean_days = set(day[core]), set(day[clean]) - set(day[core])
    if _no_majority(len(core_days), len(clean_days)):
        cols = f"'{m.columns[POWER]}' / '{m.columns[IRRADIANCE]}'"
        why = (f"{n} sunlit rows on {len(core_days)} days sit about 10^{abs(off):.1f} from the rest ({len(clean_days)} "
               "days): the two scales are held by near-equal shares, so neither is a reference for the other and no "
               "conversion can be tested — each share is consistent with itself")
        led.add(Repair(_slug(MIXED_SCALE), MIXED_SCALE, cols, "refused", n, "none", "which share is the reference",
                       days=days, detail=f"{cols} — {why}"))
        led.refuse("Mixed units in one column", n, f"column {cols}: {why}. Every candidate conversion was set aside "
                   "for want of a reference. Fix: export one unit throughout and upload again")
        return
    sun = _sunlit(can)
    best, results = None, []
    for col, exps in SCALE_CANDIDATES.items():
        src = m.columns[col]
        for e in exps:
            k = 10.0 ** e
            lr_after = lr + (e if col == POWER else -e)
            ratio = deviation_score(lr[clean], lr[core], {"x": lr_after[core]}, center=True)
            cont, _ = same_hour_score(can[col], t, span, {"x": lambda x, k=k: x * k}, valid=sun)
            name = f"{src} × 10^{e}"
            res = {"name": name, "col": col, "k": k, "ratio": ratio, "cont": cont}
            results.append(res)
            if ratio is None or cont is None:
                continue
            if ratio.passes("x") and cont.passes("x"):
                if best is None or ratio.after["x"] < best["ratio"].after["x"]:
                    best = res
    # COMPARATIVE evidence when no candidate brings its column fully inside the same-hour band (neighbouring days differ
    # by their weather): the ratio alone cannot say which column moved, but continuity can. Exactly one candidate that
    # restores the ratio moves its column TOWARD its neighbouring days, and every rival that also restores the ratio
    # moves its own column AWAY: the data says which column changed scale, and that one is applied.
    restoring = [r for r in results if r["ratio"] is not None and r["cont"] is not None and r["ratio"].passes("x")]
    toward = [r for r in restoring if r["cont"].after["x"] < r["cont"].before]
    away = [r for r in restoring if r["cont"].after["x"] > r["cont"].before]
    comparative = False
    if best is None and len(toward) == 1 and len(away) == len(restoring) - 1:
        best, comparative = toward[0], True
    if best is not None:
        rivals = [r for r in restoring if r is not best]
    elif not restoring:
        why_not = "no candidate (power × 10^±3, ±6; irradiance × 10^±3) brings the ratio back"
    elif len(toward) > 1:
        why_not = ("both " + " and ".join(r["name"] for r in toward) + " restore the ratio and move their columns "
                   "toward neighbouring days: which column changed scale cannot be told")
    else:
        why_not = ("the candidates that restore the ratio (" + ", ".join(r["name"] for r in restoring) + ") do not move "
                   "their columns toward neighbouring days: the data does not confirm a scale change")
    tried = [{"candidate": r["name"], "ratio_after": round(r["ratio"].after["x"], 3) if r["ratio"] else None,
              "continuity_before": round(r["cont"].before, 3) if r["cont"] else None,
              "continuity_after": round(r["cont"].after["x"], 3) if r["cont"] else None} for r in results]
    chosen = best or min((r for r in results if r["ratio"]), key=lambda r: r["ratio"].after["x"], default=None)
    col = (chosen or {}).get("col", POWER)
    ratio, cont = (chosen or {}).get("ratio"), (chosen or {}).get("cont")
    if best is None and _not_confirmed(led, MIXED_SCALE, m.columns[POWER], ratio, f"{n} rows off the ratio"):
        return
    src = m.columns[col] if best is not None else f"{m.columns[POWER]} / {m.columns[IRRADIANCE]}"
    rid = f"mixed_scale:{src}"
    out = led.outcome(rid, best is not None)
    unit = {POWER: "power", IRRADIANCE: "irradiance"}[col]
    line = (f"{src} — {int(span.sum())} rows on {_days_text(days)} sit about 10^{off:+.1f} off the rest of the file's "
            "power/irradiance ratio. ")
    if out == "repaired":
        line += (f"Rescaled ({chosen['name']}). The power/irradiance ratio now sits {ratio.after['x']:.2f} σ from the "
                 f"other rows' (before: {ratio.before:.1f} σ; pass ≤ {ratio.threshold:.2f} σ); the {unit} column "
                 f"against the same hours on neighbouring days {cont.after['x']:.2f} σ (before {cont.before:.1f} σ; "
                 f"pass ≤ {cont.threshold:.2f} σ)")
        line += ("." if not comparative else
                 ", outside that band (neighbouring days differ by their weather) but moved TOWARD it, while "
                 + ("; ".join(f"{r['name']} moved its column away ({r['cont'].before:.1f} -> "
                              f"{r['cont'].after['x']:.1f} σ)" for r in rivals) if rivals else "no other candidate "
                    "restores the ratio") + ": the data says which column changed scale.")
    else:
        line += (f"{why_not[0].upper()}{why_not[1:]} (closest: {chosen['name'] if chosen else 'none'}, ratio "
                 f"{ratio.after['x'] if ratio else float('nan'):.1f} σ, pass ≤ "
                 f"{ratio.threshold if ratio else float('nan'):.2f} σ): quarantined, not converted."
                 if out == "quarantined" else f"Reverted: {chosen['name']} not applied; the rows are quarantined.")
    led.add(Repair(rid, MIXED_SCALE, src, out, int(span.sum()), chosen["name"] if chosen else "",
                   "(1) power/irradiance log ratio against the unaffected rows; (2) the column against the same hours "
                   "on the nearest unaffected days", "σ", ratio.before if ratio else None,
                   ratio.after["x"] if ratio else None, ratio.threshold if ratio else None,
                   f"{Q:.0%} of the unaffected rows' own distance from their reference",
                   "the unaffected rows' ratio; the same hours on neighbouring days", tried, days, line))
    if unknown.any():
        line += (f" {int(unknown.sum())} rows on {_days_text(_days(t, unknown))} were too dim all day to screen and "
                 "sit between a day on each scale: their scale cannot be told, so they are quarantined, not guessed.")
        led.records[-1].detail = line
        _quarantine(quarantine, unknown, f"{MIXED_SCALE}: scale unknown (too dim to screen, between the two scales)")
    if out == "repaired":
        new = can.loc[span, col] * chosen["k"]
        can.loc[span, col] = new
        df.loc[span, src] = _to_source(m, col, new)
    else:
        _quarantine(quarantine, span, f"{MIXED_SCALE}: {src} ({out})")


def whole_column_scale(df, raw, t, can, m, led: Ledger) -> None:
    """The whole power column on the wrong scale. Only a STATED capacity can test it: with a fitted capacity the
    performance ratio is ~1 at any scale by construction, so the scale is untestable and nothing is applied.
    Test: the performance-ratio median against the stated capacity lands inside the physical band for exactly one
    candidate scale."""
    from src.ingestion.ladders import _stated_capacity
    src = m.columns[POWER]
    inferred = [c for c in m.conversions if c.get("inferred_from_values_only") and c["canonical"] in (POWER, IRRADIANCE)]
    stated = _stated_capacity(raw)
    if stated is None:
        if inferred:
            c = inferred[0]
            led.add(Repair(f"whole_scale:{c['column']}", WHOLE_SCALE, c["column"], "not testable", detail=(
                f"{c['column']} — read as {c['from_unit']} from its value range at Detect; with no stated capacity the "
                "fitted capacity absorbs any scale, so no test can confirm the unit. The value-range reading stands "
                "and is shown as unconfirmed")))
        else:
            led.none(WHOLE_SCALE, src, "no unit read from values alone; no stated capacity")
        return
    cap, cap_col = stated
    sun = (can[IRRADIANCE] >= CFG.SUNLIT_W) & (can[POWER] > 0)
    if sun.sum() < 2 * MIN_ROWS:
        led.add(Repair(f"whole_scale:{src}", WHOLE_SCALE, src, "not testable", detail="too few sunlit rows"))
        return
    pr = (can.loc[sun, POWER] / (cap * can.loc[sun, IRRADIANCE] / PH.G_STC_W_M2)).median()
    lo, hi = PH.PR_MEDIAN_PLAUSIBLE
    if lo <= pr <= hi:
        led.none(WHOLE_SCALE, src, f"performance-ratio median {pr:.3f} against the stated capacity '{cap_col}'")
        return
    fits = {e: pr * 10.0 ** e for e in (3, -3, 6, -6) if lo <= pr * 10.0 ** e <= hi}
    rid = f"whole_scale:{src}"
    passed = len(fits) == 1
    out = led.outcome(rid, passed, failed="reported")
    e = next(iter(fits)) if passed else None
    led.add(Repair(rid, WHOLE_SCALE, src, out, int(len(can)) if out == "repaired" else 0,
                   f"{src} × 10^{e}" if e is not None else "", "performance-ratio median against the stated capacity",
                   "PR", pr, fits.get(e) if e is not None else None, None,
                   f"the physical band {lo}-{hi} (src.physics)", f"stated capacity '{cap_col}' = {cap:g} W",
                   [{"candidate": f"× 10^{k}", "after": round(pr * 10.0 ** k, 4)} for k in (3, -3, 6, -6)], [],
                   f"{src} — performance-ratio median {pr:.4g} against the stated capacity {cap:g} W. "
                   + (f"Rescaled × 10^{e}: it becomes {fits[e]:.3f}, inside {lo}-{hi}." if out == "repaired" else
                      "No single scale brings it inside the physical band: left as read; ASSESS re-derives the "
                      "capacity.")))
    if out == "repaired":
        can[POWER] = can[POWER] * 10.0 ** e
        df[src] = _to_source(m, POWER, can[POWER]).to_numpy()


def temperature_whole_column(df, can, m, led: Ledger, dropped: Optional[list] = None) -> None:
    """A temperature column whose unit (°F or K) was read from its VALUE RANGE alone, tested by physics: module and
    ambient converge at night. Hypotheses: the unit as read, or °C (the conversion undone). The other temperature
    column is the anchor, when its own unit is not itself a value-range reading. A hypothesis passes when its median
    night gap is inside the night gap's own spread (the two-sided bound at the reference quantile)."""
    z = _z_two_sided()
    for c in TEMPERATURES:
        conv = next((x for x in m.conversions if x["canonical"] == c and x.get("inferred_from_values_only")), None)
        if conv is None or c not in can:
            continue
        src, other = m.columns[c], (AMBIENT_TEMP if c == MODULE_TEMP else MODULE_TEMP)
        rid = f"whole_scale:{src}"
        anchored = other in can and IRRADIANCE in can and not any(
            x["canonical"] == other and x.get("inferred_from_values_only") for x in m.conversions)
        if not anchored:
            led.add(Repair(rid, WHOLE_SCALE, src, "not testable", detail=(
                f"{src} — read as {conv['from_unit']} from its value range at Detect; no anchor to test it (module and "
                "ambient converge at night, but the other temperature column is absent or itself read from values). "
                "The value-range reading stands, shown as unconfirmed")))
            continue
        night = can[IRRADIANCE] < CFG.NIGHT_IRRADIANCE_W
        as_c = pd.to_numeric(df[src], errors="coerce")
        hyp = {f"as read ({conv['from_unit']})": can[c], "°C (conversion undone)": as_c}
        stat = {}
        for k, v in hyp.items():
            gap = (v - can[other])[night].dropna()
            sg = robust_sigma(gap)
            stat[k] = abs(float(gap.median())) / sg if len(gap) >= 2 * MIN_ROWS and np.isfinite(sg) else float("nan")
        read, undone = stat[f"as read ({conv['from_unit']})"], stat["°C (conversion undone)"]
        tried = [{"candidate": k, "after": round(v, 3) if np.isfinite(v) else None} for k, v in stat.items()]
        if not (np.isfinite(read) and np.isfinite(undone)):
            led.add(Repair(rid, WHOLE_SCALE, src, "not testable", detail=f"{src} — too few night rows to test the "
                           f"unit read from values ({conv['from_unit']})"))
            continue
        if read <= z:
            led.none(WHOLE_SCALE, src, f"{src} read as {conv['from_unit']} from values: confirmed, its night gap to "
                                       f"{m.columns[other]} is {read:.2f} of its own spread (≤ {z:.2f})")
            continue
        out = led.outcome(rid, undone <= z, failed="quarantined" if dropped is not None else "reported")
        if out == "quarantined":                       # neither reading fits physics: an unrepairable optional column
            dropped.append(c)
            led.add(Repair(rid, WHOLE_SCALE, src, out, 0,                  # no row leaves training: the column does
                           f"read {src} as °C (undo the {conv['from_unit']} conversion inferred from values)",
                           f"median night gap to {m.columns[other]} in units of its own spread (module and ambient "
                           "converge at night)", "σ", read, undone, z, f"{Q:.0%} two-sided bound",
                           f"{m.columns[other]} at night", tried, [],
                           f"{src} — neither reading fits: as {conv['from_unit']} its night gap to {m.columns[other]} "
                           f"is {read:.1f} σ, as °C {undone:.1f} σ (pass ≤ {z:.2f}). The column is dropped from the "
                           "features (it is optional); the model trains without it."))
            continue
        led.add(Repair(rid, WHOLE_SCALE, src, out, int(can[c].notna().sum()) if out == "repaired" else 0,
                       f"read {src} as °C (undo the {conv['from_unit']} conversion inferred from values)",
                       f"median night gap to {m.columns[other]} in units of its own spread (module and ambient "
                       "converge at night)", "σ", read, undone, z, f"{Q:.0%} two-sided bound", f"{m.columns[other]} "
                       "at night", tried, [],
                       f"{src} — read as {conv['from_unit']} from its value range, its night gap to "
                       f"{m.columns[other]} is {read:.1f} σ. "
                       + ("As °C it is " if out == "repaired" else "As °C it would be ") + f"{undone:.2f} σ "
                       f"(pass ≤ {z:.2f}): " + ("read as °C; a minority on another scale is then the subset "
                                                 "repair's to test." if out == "repaired" else "left as read.")))
        if out == "repaired":
            m.units[c] = "°C"
            m.conversions = [x for x in m.conversions if x is not conv]
            m.choices[f"unit:{c}"] = {"chosen": "°C", "candidates": [conv["from_unit"]],
                                      "why": "repair ladder: the value-range reading failed the night-convergence test"}
            can[c] = as_c


def temperature_units(df, t, can, m, led: Ledger, quarantine: pd.Series, dropped: list) -> None:
    """A subset of a temperature column on a second scale. Candidates: °F -> °C, K -> °C, and °C read as °F. Test:
    the converted values against the same hours on the nearest unaffected days, in the column's own spread."""
    from src.cleaning.intake import second_temperature_scale
    cands = {"°F → °C: (x − 32) × 5/9": lambda x: (x - 32.0) * 5.0 / 9.0,
             "K → °C: x − 273.15": lambda x: x - PH.KELVIN_OFFSET,
             "°C read as °F, undone: x × 9/5 + 32": lambda x: x * 9.0 / 5.0 + 32.0}
    temperature_whole_column(df, can, m, led, dropped)
    for c in TEMPERATURES:
        if c not in can or c in dropped:
            continue
        src = m.columns[c]
        hit = second_temperature_scale(can[c], t, module=(c == MODULE_TEMP))
        if not hit:
            led.none(TEMP_UNITS, src)
            continue
        mask = hit["mask"]
        n = int(mask.sum())
        days = hit["days"]
        rid = f"temperature_units:{src}"
        if _no_majority(n, int((~mask & can[c].notna()).sum())):
            led.add(Repair(rid, TEMP_UNITS, src, "quarantined", 0, "none",
                           detail=f"{src} — {n} values on a second scale held by a near-equal share: neither is a "
                                  "reference for the other. The column is dropped from the features (it is optional)"))
            dropped.append(c)
            continue
        sc, used = same_hour_score(can[c], t, mask, cands)
        if sc is None:
            out = led.outcome(rid, False)
            led.add(Repair(rid, TEMP_UNITS, src, out, n, "", detail=f"{src} — {n} values on a second scale: too few "
                           "unaffected rows to test a conversion against: quarantined"))
            _quarantine(quarantine, mask, f"{TEMP_UNITS}: {src} (no test possible)")
            continue
        if _not_confirmed(led, TEMP_UNITS, src, sc, f"{n} values on {_days_text(days)}"):
            continue
        best = sc.best
        out = led.outcome(rid, sc.passes(best))
        ref = _reference_days(t, used)
        led.add(Repair(rid, TEMP_UNITS, src, out, n, best, "converted values against the same hours on the nearest "
                       "unaffected days", "σ", sc.before, sc.after[best], sc.threshold,
                       f"{Q:.0%} of the column's own rows from the same hours on their neighbouring days "
                       f"({sc.n_reference} rows)", f"same hours on {ref}", sc.tried(), days,
                       f"{src} — {n} values on {_days_text(days)} were on a {hit['scale']} scale. "
                       + ("Converted to °C. Repaired values" if out == "repaired" else
                          "Not converted (quarantined): the best conversion's values" if out == "quarantined" else
                          "Reverted: not converted, quarantined. Converted values would")
                       + f" fall within {sc.after[best]:.1f} σ of the same hours on {ref}; before conversion they sat "
                       f"{sc.before:.1f} σ away (pass ≤ {sc.threshold:.2f} σ)."))
        if out == "repaired":
            new = cands[best](can.loc[mask, c])
            can.loc[mask, c] = new
            df.loc[mask, src] = _to_source(m, c, new)
        else:
            _quarantine(quarantine, mask, f"{TEMP_UNITS}: {src} ({out})")


def temperatures_swapped(df, t, can, m, led: Ledger, quarantine: pd.Series) -> None:
    """Days on which module and ambient are swapped. Physics: an operating module is warmer than the air under sun.
    Detect: days whose median (module − ambient) under sun is negative. Repair: swap the two on those days. Test: the
    swapped days' median (module − ambient) against the unaffected days' distribution of the same quantity."""
    if not {MODULE_TEMP, AMBIENT_TEMP, IRRADIANCE} <= set(can.columns):
        led.none(SWAP, "", "needs module, ambient and irradiance")
        return
    d = (can[MODULE_TEMP] - can[AMBIENT_TEMP]).where(quarantine.isna())    # rows another repair already took out
    sun = (can[IRRADIANCE] >= CFG.SUNLIT_W) & d.notna()
    day = pd.to_datetime(t).dt.normalize()
    per = d[sun].groupby(day[sun]).median()
    per = per[sun.groupby(day).sum().reindex(per.index) >= 3]
    bad = per[per < 0]
    cols = f"{m.columns[MODULE_TEMP]} / {m.columns[AMBIENT_TEMP]}"
    if bad.empty:
        led.none(SWAP, cols, "module exceeds ambient under sun on every day")
        return
    good = per[per >= 0]
    rows = day.isin(bad.index)
    rid = f"swap:{cols}"
    if len(good) < 2 * MIN_ROWS:
        out = led.outcome(rid, False)
        led.add(Repair(rid, SWAP, cols, out, int(rows.sum()), "swap", detail=f"{cols} — module colder than ambient "
                       f"under sun on {len(bad)} days, but only {len(good)} unaffected days to test a swap against: "
                       "quarantined"))
        _quarantine(quarantine, rows, f"{SWAP}: {cols} (no test possible)")
        return
    sc = deviation_score(good, bad, {"swap": -bad}, center=True)
    if sc is None or _not_confirmed(led, SWAP, cols, sc, f"{len(bad)} days with module below ambient"):
        if sc is None:
            led.add(Repair(rid, SWAP, cols, "not testable", detail="too few unaffected days"))
        return
    out = led.outcome(rid, sc.passes("swap"))
    days = [str(x.date()) for x in bad.index]
    led.add(Repair(rid, SWAP, cols, out, int(rows.sum()), "swap the two columns on those days",
                   "median (module − ambient) under sun per day, against the unaffected days", "σ", sc.before,
                   sc.after["swap"], sc.threshold, f"{Q:.0%} of the unaffected days' own distance from their median",
                   f"{len(good)} unaffected days", sc.tried(), days,
                   f"{cols} — module colder than ambient under sun on {_days_text(days)}. "
                   + ("Swapped on those days: module now exceeds ambient as on the other days, "
                      if out == "repaired" else "Not swapped (quarantined): ")
                   + f"{sc.after['swap']:.2f} σ from them (before {sc.before:.1f} σ; pass ≤ {sc.threshold:.2f} σ)."))
    if out == "repaired":
        a, b = m.columns[MODULE_TEMP], m.columns[AMBIENT_TEMP]
        mod, amb = can.loc[rows, MODULE_TEMP].copy(), can.loc[rows, AMBIENT_TEMP].copy()
        can.loc[rows, MODULE_TEMP], can.loc[rows, AMBIENT_TEMP] = amb, mod
        df.loc[rows, a] = _to_source(m, MODULE_TEMP, amb)
        df.loc[rows, b] = _to_source(m, AMBIENT_TEMP, mod)
    else:
        _quarantine(quarantine, rows, f"{SWAP}: {cols} ({out})")


def value_repairs(df: pd.DataFrame, raw: pd.DataFrame, t: pd.Series, can: pd.DataFrame, m: ColumnMapping,
                  led: Ledger) -> tuple[pd.Series, list]:
    """Every value-level repair in order. Mutates ``df`` (source units) and ``can`` (canonical) for the repairs that
    passed; returns (per row: the reason it is quarantined, or None; optional features dropped)."""
    quarantine = pd.Series(None, index=df.index, dtype=object)       # row -> the reason it leaves training
    dropped: list = []
    have = POWER in can and IRRADIANCE in can
    if have:
        cumulative_energy(df, t, can, m, led)
        if led.refusal:
            return quarantine, dropped
        sign_flip(df, t, can, m, led, quarantine)
        mixed_scale(df, t, can, m, led, quarantine)
        if led.refusal:
            return quarantine, dropped
        whole_column_scale(df, raw, t, can, m, led)
    else:
        for d in (CUMULATIVE, SIGN, MIXED_SCALE, WHOLE_SCALE):
            led.add(Repair(_slug(d), d, "", "not testable", detail="needs power and irradiance"))
    temperature_units(df, t, can, m, led, quarantine, dropped)
    if dropped:                                     # a dropped column is no reference for a swap test
        led.add(Repair(_slug(SWAP), SWAP, "", "not testable",
                       detail=f"{', '.join(dropped)} dropped from the features: no pair to test a swap on"))
    else:
        temperatures_swapped(df, t, can, m, led, quarantine)
    return quarantine, dropped


def summary(records: list[dict]) -> dict:
    """Counts for the result line."""
    by = {}
    for r in records:
        by[r["outcome"]] = by.get(r["outcome"], 0) + 1
    return {"applied": by.get("repaired", 0), "quarantined": by.get("quarantined", 0),
            "refused": by.get("refused", 0), "reverted": by.get("reverted", 0), "by_outcome": by,
            "rows_repaired": sum(r["rows"] for r in records if r["outcome"] == "repaired")}
