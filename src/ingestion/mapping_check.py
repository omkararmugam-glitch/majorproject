"""Confirm by physics: every mapping decision is tested against what the quantity must do, and the best-scoring
candidate is assigned. A person is asked only when two or more candidates for a REQUIRED field score within
``CFG.MAPPING_TIE_MARGIN`` of the top score: the data cannot tell them apart, so guessing would be a coin toss. The
person is shown EVERY candidate within the margin, not just the top two (the right column may be third).

Candidates for a field:
  * the columns whose NAME matches that field (``src.schema.detect_schema``: alias match plus plausible values);
  * only for a required field with no such column: every unlabelled numeric column, excluding energy columns (those
    are converted by the energy path, never mapped as power) and constant columns. An unlabelled column must reach
    ``CFG.MAPPING_MIN_SCORE`` to be a candidate at all.

Tests (each a share or a fit quality in [0, 1]; a field's score is the PRODUCT of the tests that ran, so every test
must hold; "fit" is 1 - residual SD / SD of a straight-line fit, which does not saturate the way R² does near 1):

  timestamp     parses as datetime; unique after sorting (monotonic); share of steps equal to the dominant step
  power         non-negative share; fit on the irradiance candidate (the target is what irradiance explains best).
                A current column tracks irradiance as well as power does: if one is the only other candidate they
                tie and a person is asked (see power_tests for why no temperature test separates them)
  irradiance    non-negative share (>= -4 W/m², BSRN lower bound); share at or below the physical ceiling (max
                extraterrestrial + POA allowance, src.physics); fit against the power candidate; and, only when the
                file itself carries a latitude and longitude, agreement between "sun above the horizon" at that place
                and "reading above the radiometer floor" (zero at night, positive in daylight, for any plane).
                Without a location in the file that test is "could not run"
  module_temp   rise with irradiance: the slope of (module - ambient) on irradiance against the Faiman steady-state
                slope 1 / (u0 + u1 * mean wind); convergence with ambient at the lowest-irradiance decile relative to
                the highest
  ambient_temp  share inside the air-temperature records; lag-1 smoothness; no irradiance-driven rise as large as a
                module's (1 - slope * u0)
  wind_speed    non-negative and inside the wind record; weak correlation with irradiance (1 - |r|)

Nothing here reads a value fitted to another dataset, and no LLM is involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src import physics as PH
from src.config import CFG
from src.schema import (AMBIENT_TEMP, CANONICAL, IRRADIANCE, MODULE_TEMP, POWER, REQUIRED, TIMESTAMP, WIND_SPEED,
                        ColumnMapping, alias_match, normalize_name)

ENERGY_WORDS = ("energy", "eac", "edc", "kwh", "wh", "meter", "export", "production")
LAT_WORDS, LON_WORDS = ("lat", "latitude"), ("lon", "lng", "long", "longitude")


@dataclass
class Score:
    column: str
    score: float
    tests: dict = field(default_factory=dict)            # name -> value in [0, 1], or a "could not run: ..." string

    def to_dict(self) -> dict:
        return {"column": self.column, "score": round(self.score, 4),
                "tests": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.tests.items()}}


def _combine(tests: dict) -> float:
    """The field score: the PRODUCT of the tests that ran (every test must hold; a mean would let tests every valid
    column passes dilute the one that tells two columns apart)."""
    vals = [v for v in tests.values() if isinstance(v, float) and np.isfinite(v)]
    return float(np.prod(vals)) if vals else 0.0


def _fit(r2: float) -> float:
    """1 - residual SD / SD: the fit as a share of the column's spread. Unlike R² it does not saturate near 1, so a
    column that leaves 9x the unexplained variance of another scores visibly lower."""
    return _clip(1 - np.sqrt(max(0.0, 1 - r2)))


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x))) if np.isfinite(x) else 0.0


def _num(df: pd.DataFrame, col: str, canon: Optional[str] = None, unit: Optional[str] = None) -> pd.Series:
    """Numeric values of ``col``, converted to the canonical unit when one was detected (a °F column scored in °C)."""
    from src.units import CONVERTERS
    s = pd.to_numeric(df[col], errors="coerce").astype(float)
    f = (CONVERTERS.get(canon) or {}).get(unit) if canon and unit else None
    return f(s) if f else s


def _r2(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """(R² of y = a + b x, slope b) on rows where both are finite."""
    m = np.isfinite(y.to_numpy()) & np.isfinite(x.to_numpy())
    if m.sum() < 3:
        return 0.0, 0.0
    xv, yv = x.to_numpy()[m], y.to_numpy()[m]
    if np.std(xv) == 0 or np.std(yv) == 0:
        return 0.0, 0.0
    b, a = np.polyfit(xv, yv, 1)
    res = yv - (a + b * xv)
    return _clip(1 - res.var() / yv.var()), float(b)


def _corr(a: pd.Series, b: pd.Series) -> float:
    m = np.isfinite(a.to_numpy()) & np.isfinite(b.to_numpy())
    if m.sum() < 3 or np.std(a.to_numpy()[m]) == 0 or np.std(b.to_numpy()[m]) == 0:
        return 0.0
    return float(np.corrcoef(a.to_numpy()[m], b.to_numpy()[m])[0, 1])


# --------------------------------------------------------------------------- per-field tests
def timestamp_tests(s: pd.Series) -> dict:
    t = s if pd.api.types.is_datetime64_any_dtype(s) else pd.to_datetime(s, errors="coerce", format="mixed")
    parsed = float(t.notna().mean()) if len(t) else 0.0
    tt = t.dropna().sort_values()
    unique = float(tt.nunique() / len(tt)) if len(tt) else 0.0
    steps = tt.diff().dropna()
    steps = steps[steps > pd.Timedelta(0)]
    regular = float((steps == steps.mode().iloc[0]).mean()) if len(steps) else 0.0
    return {"parses as datetime": parsed, "monotonic after sort (unique share)": unique,
            "plausible interval (share of steps at the dominant step)": regular}


def power_tests(p: pd.Series, g: Optional[pd.Series]) -> dict:
    """Not tested: whether output falls as the module heats. That would separate power from current, but on a
    horizontal irradiance column p / g also varies with sun angle, which correlates with temperature, so the fitted
    coefficient there has the wrong sign on valid power (+0.018 /°C on the ambiguous fixture) and the test would
    zero a correct column. Power and a current column can therefore tie; then a person is asked."""
    out = {"non-negative share": float((p.dropna() >= 0).mean()) if p.notna().any() else 0.0}
    if g is None:
        out["explained by irradiance (1 - residual SD / SD)"] = "could not run: no irradiance candidate"
        return out
    r2, b = _r2(p, g)
    out["explained by irradiance (1 - residual SD / SD)"] = _fit(r2) if b > 0 else 0.0
    return out


def _clear_sky_agreement(g: pd.Series, t: pd.Series, lat: float, lon: float) -> float:
    """Share of rows where 'the sun is above the horizon' (computed for the file's own location and date) agrees with
    'the reading is above the radiometer floor' (|-4| W/m², BSRN). Zero at night and positive in daylight, for any
    plane: it says whether the column is irradiance, not which plane it is."""
    import pvlib
    tt = pd.to_datetime(t, errors="coerce", format="mixed")
    ok = tt.notna() & g.notna()
    if ok.sum() < 3:
        return 0.0
    idx = pd.DatetimeIndex(tt[ok])
    if idx.tz is not None:                                     # the file states its zone: the instants are absolute
        utc = idx.tz_convert("UTC")
    else:
        off = round(lon / 15.0)                                # solar-time clock from the file's own longitude
        utc = (idx - pd.Timedelta(hours=off)).tz_localize("UTC")
    up = pvlib.solarposition.get_solarposition(utc, lat, lon)["apparent_elevation"].to_numpy() > 0
    lit = g[ok].to_numpy() > abs(PH.IRRADIANCE_LB_PHYSICAL)
    return float((up == lit).mean())


def irradiance_tests(g: pd.Series, p: Optional[pd.Series], t: Optional[pd.Series],
                     location: Optional[tuple[float, float]]) -> dict:
    ceiling = float(PH.irradiance_bounds(None)[1])            # unknown kind: the looser of POA and GHI
    v = g.dropna()
    out = {"non-negative share (>= -4 W/m², BSRN)": float((v >= PH.IRRADIANCE_LB_PHYSICAL).mean()) if len(v) else 0.0,
           "at or below the physical ceiling": float((v <= ceiling).mean()) if len(v) else 0.0}
    if p is None:
        out["explains power (1 - residual SD / SD)"] = "could not run: no power candidate"
    else:
        r2, b = _r2(p, g)
        out["explains power (1 - residual SD / SD)"] = _fit(r2) if b > 0 else 0.0
    if location is None or t is None:
        out["tracks clear sky (zero at night, positive in daylight)"] = ("could not run: no latitude / longitude "
                                                                         "in the file")
    else:
        out["tracks clear sky (zero at night, positive in daylight)"] = _clear_sky_agreement(g, t, *location)
    return out


def _faiman_slope(wind: Optional[pd.Series]) -> float:
    u0, u1 = CFG.FAIMAN_U0_U1
    ws = float(wind.mean()) if wind is not None and wind.notna().any() else 0.0
    return 1.0 / (u0 + u1 * max(ws, 0.0))


def module_tests(tm: pd.Series, g: pd.Series, ta: Optional[pd.Series], wind: Optional[pd.Series]) -> dict:
    rise = tm - ta if ta is not None else tm
    _, slope = _r2(rise, g)
    out = {"exceeds ambient as irradiance rises (slope / Faiman slope)": _clip(slope / _faiman_slope(wind))}
    if ta is None:
        out["converges with ambient at night"] = "could not run: no ambient candidate"
        return out
    d = (tm - ta).abs()
    ok = g.notna() & d.notna()
    if ok.sum() < 20:
        out["converges with ambient at night"] = "could not run: too few rows"
        return out
    lo_q, hi_q = g[ok].quantile([0.1, 0.9])
    low, high = d[ok & (g <= lo_q)].median(), d[ok & (g >= hi_q)].median()
    out["converges with ambient at night"] = _clip(1 - low / high) if high and high > 0 else 0.0
    return out


def ambient_tests(ta: pd.Series, g: Optional[pd.Series], t: Optional[pd.Series]) -> dict:
    lo, hi = PH.AIR_TEMP_C
    v = ta.dropna()
    out = {"inside the air-temperature records": float(v.between(lo, hi).mean()) if len(v) else 0.0}
    if t is not None:
        order = pd.to_datetime(t, errors="coerce", format="mixed").sort_values().index
        s = ta.loc[order]
        out["smooth (lag-1 autocorrelation)"] = _clip(_corr(s.iloc[1:].reset_index(drop=True),
                                                            s.iloc[:-1].reset_index(drop=True)))
    if g is None:
        out["no module-sized irradiance rise"] = "could not run: no irradiance candidate"
    else:
        _, slope = _r2(ta, g)
        out["no module-sized irradiance rise"] = _clip(1 - max(slope, 0.0) * CFG.FAIMAN_U0_U1[0])
    return out


def wind_tests(w: pd.Series, g: Optional[pd.Series]) -> dict:
    lo, hi = PH.WIND_M_S
    v = w.dropna()
    out = {"non-negative and inside the wind record": float(v.between(lo, hi).mean()) if len(v) else 0.0}
    out["weakly tied to irradiance (1 - |r|)"] = (_clip(1 - abs(_corr(w, g))) if g is not None
                                                 else "could not run: no irradiance candidate")
    return out


# --------------------------------------------------------------------------- candidates and assignment
def _file_location(df: pd.DataFrame) -> Optional[tuple[float, float]]:
    """A latitude and longitude READ from the file (a constant column of each), else None."""
    lat = lon = None
    for c in df.columns:
        n = normalize_name(c)
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty or s.nunique() != 1:
            continue
        if n in LAT_WORDS and -90 <= s.iloc[0] <= 90:
            lat = float(s.iloc[0])
        elif n in LON_WORDS and -180 <= s.iloc[0] <= 180:
            lon = float(s.iloc[0])
    return (lat, lon) if lat is not None and lon is not None else None


# a column whose NAME states another quantity is never an unlabelled candidate for power or irradiance: a DC current
# rises with sunlight exactly as irradiance does, so the physics tests alone cannot tell them apart (whole tokens only)
OTHER_QUANTITY_TOKENS = {"current", "currents", "amps", "amp", "voltage", "volt", "volts", "vdc", "vac", "idc", "iac",
                         "temp", "temperature", "humidity", "rh", "pressure", "direction", "freq", "frequency",
                         "status", "fault", "pf", "factor", "count"}
# a bare unit token for amperes / volts directly before a statistic word ('a_avg', 'battery_v_min'): a current or a
# voltage, never power or irradiance (pvdaq_1256 / 1219: 'a_avg' was taken as irradiance). Alone ('col_a') it is no unit.
UNIT_OTHER_TOKENS = {"a", "v", "ma", "mv", "kv"}
STAT_TOKENS = {"avg", "mean", "min", "max", "sum", "inst", "std", "sd"}


def _states_other_quantity(name: str) -> bool:
    import re
    toks = [x for x in re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name)).lower()) if x]
    if set(toks) & OTHER_QUANTITY_TOKENS:
        return True
    return any(a in UNIT_OTHER_TOKENS and b in STAT_TOKENS for a, b in zip(toks, toks[1:]))


def _unlabelled(df: pd.DataFrame, taken: set, canon: Optional[str] = None) -> list[str]:
    from src.ingestion.graph import states_power
    out = []
    for c in df.columns:
        c = str(c)
        n = normalize_name(c)
        if c in taken or alias_match(c) is not None or any(w in n for w in ENERGY_WORDS)                 or _states_other_quantity(c):
            continue
        if canon == IRRADIANCE and states_power(c):   # 'real_power_pha_kw' says power: never irradiance (pvdaq_1416)
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() >= CFG.INTAKE_NUMERIC_SHARE and s.nunique() > 1:
            out.append(c)
    return out


def candidates(df: pd.DataFrame, m: ColumnMapping) -> dict[str, tuple[list[str], str]]:
    """{field: ([columns], where they came from)}: named columns first; unlabelled ones only for a required field
    that has no named column."""
    taken = {str(c) for v in m.ambiguities.values() for c in v} | {str(c) for c in m.columns.values()}
    out = {}
    for canon in CANONICAL:
        named = list(m.ambiguities.get(canon) or ([m.columns[canon]] if canon in m.columns else []))
        if named:
            out[canon] = ([str(c) for c in named], "named")
        elif canon in REQUIRED and canon != TIMESTAMP:
            out[canon] = (_unlabelled(df, taken, canon), "unlabelled")
    return out


def verify(df: pd.DataFrame, m: ColumnMapping) -> dict:
    """Score every candidate assignment; return the decision per field.

    ``{"fields": {canon: {"chosen", "scores": [...], "source", "tie", "why"}}, "location_in_file": ...,
    "margin": ..., "min_score": ...}``. A field with a ``tie`` needs a person; its ``chosen`` is the provisional top
    scorer (deterministic), never silently final."""
    from src.units import detect_unit
    cands = candidates(df, m)
    loc = _file_location(df)
    unit = dict(m.units)

    def conv(canon, col):
        u = unit.get(canon) if m.columns.get(canon) == col else detect_unit(canon, df[col], col).unit
        return _num(df, col, canon, u)

    tcol = None
    fields: dict = {}
    # timestamp
    if TIMESTAMP in cands:
        sc = [Score(c, 0.0, timestamp_tests(df[c])) for c in cands[TIMESTAMP][0]]
        for s in sc:
            s.score = _combine(s.tests)
        fields[TIMESTAMP] = sc
        tcol = max(sc, key=lambda s: s.score).column if sc else None
    t = df[tcol] if tcol else None
    # power and irradiance, jointly: each pair scored, each field takes its best pair
    pcs, gcs = (cands.get(POWER) or ([], ""))[0], (cands.get(IRRADIANCE) or ([], ""))[0]
    pv = {c: conv(POWER, c) for c in pcs}
    gv = {c: conv(IRRADIANCE, c) for c in gcs}
    p_scores = []
    for pc in pcs:
        # never against itself: a column 'explains' itself perfectly (pvdaq_1256: a current won power AND irradiance)
        tries = ([Score(pc, 0.0, power_tests(pv[pc], gv[gc])) for gc in gcs if gc != pc]
                 or [Score(pc, 0.0, power_tests(pv[pc], None))])
        for s in tries:
            s.score = _combine(s.tests)
        p_scores.append(max(tries, key=lambda s: s.score))
    fields[POWER] = p_scores
    p_best = max(p_scores, key=lambda s: s.score).column if p_scores else None
    g_scores = []
    for gc in gcs:
        if gc == p_best:                      # one column, one slot: the power column is not also the irradiance
            continue
        s = Score(gc, 0.0, irradiance_tests(gv[gc], pv.get(p_best), t, loc))
        s.score = _combine(s.tests)
        g_scores.append(s)
    fields[IRRADIANCE] = g_scores
    g_best = max(g_scores, key=lambda s: s.score).column if g_scores else None
    g = gv.get(g_best)
    # temperatures: module scored against each ambient candidate (and alone); ambient on its own tests
    wind_col = (cands.get(WIND_SPEED) or ([], ""))[0]
    wind = conv(WIND_SPEED, wind_col[0]) if wind_col else None
    mcs, acs = (cands.get(MODULE_TEMP) or ([], ""))[0], (cands.get(AMBIENT_TEMP) or ([], ""))[0]
    a_scores = []
    for ac in acs:
        s = Score(ac, 0.0, ambient_tests(conv(AMBIENT_TEMP, ac), g, t))
        s.score = _combine(s.tests)
        a_scores.append(s)
    if a_scores:
        fields[AMBIENT_TEMP] = a_scores
    a_best = max(a_scores, key=lambda s: s.score).column if a_scores else None
    if mcs and g is not None:
        ta = conv(AMBIENT_TEMP, a_best) if a_best else None
        ms = []
        for mc in mcs:
            s = Score(mc, 0.0, module_tests(conv(MODULE_TEMP, mc), g, ta, wind))
            s.score = _combine(s.tests)
            ms.append(s)
        fields[MODULE_TEMP] = ms
    if wind_col:
        ws = []
        for wc in wind_col:
            s = Score(wc, 0.0, wind_tests(conv(WIND_SPEED, wc), g))
            s.score = _combine(s.tests)
            ws.append(s)
        fields[WIND_SPEED] = ws
    out = {}
    for canon, scores in fields.items():
        src = cands[canon][1]
        eligible = [s for s in scores if src == "named" or s.score >= CFG.MAPPING_MIN_SCORE]
        ranked = sorted(eligible, key=lambda s: (-s.score, s.column))
        rejected = [s.to_dict() for s in scores if s not in eligible]
        if not ranked:
            out[canon] = {"chosen": None, "scores": [], "source": src, "tie": False, "rejected": rejected,
                          "why": ("no unlabelled column reaches the minimum score "
                                  f"{CFG.MAPPING_MIN_SCORE}" if scores else "no candidate column")}
            continue
        top = ranked[0]
        tied = [s for s in ranked if top.score - s.score < CFG.MAPPING_TIE_MARGIN]   # every one within the margin
        tie = canon in REQUIRED and len(tied) > 1
        if len(ranked) == 1:
            why = f"only candidate; physics score {top.score:.2f}"
        elif tie:
            why = (f"{len(tied)} candidates within the {CFG.MAPPING_TIE_MARGIN} margin of the top score "
                   f"{top.score:.2f} (" + ", ".join(f"'{s.column}' {s.score:.2f}" for s in tied)
                   + "), so a person decides")
        else:
            why = f"physics score {top.score:.2f} against {ranked[1].score:.2f} for '{ranked[1].column}'"
        out[canon] = {"chosen": top.column, "scores": [s.to_dict() for s in ranked], "source": src, "tie": tie,
                      "tied": [s.column for s in tied] if tie else [], "rejected": rejected, "why": why}
    return {"fields": out, "location_in_file": loc, "margin": CFG.MAPPING_TIE_MARGIN,
            "min_score": CFG.MAPPING_MIN_SCORE, "llm_calls": 0}


def apply(df: pd.DataFrame, m: ColumnMapping, v: dict) -> list[str]:
    """Assign each field its verified column (recording the scores in ``m.choices``); returns the fields tied."""
    from src.schema import apply_choice_units
    ties = []
    for canon, d in v["fields"].items():
        col = d["chosen"]
        if col is None:
            continue
        other = next((k for k, c in m.columns.items() if c == col and k != canon), None)
        if other is not None:                 # one column, one slot: the first field keeps it
            m.choices[canon] = {"chosen": None, "candidates": [s["column"] for s in d["scores"]],
                                "why": f"'{col}' already fills {other}; a column fills one slot", "scores": d["scores"],
                                "tie": False, "tied": [], "source": d["source"]}
            continue
        current = m.columns.get(canon)
        if canon in m.ambiguities or current != col:
            m.resolve(canon, col)
            apply_choice_units(m, df, canon)
        top = d["scores"][0]["score"] if d["scores"] else None
        weak = top is None or top < CFG.MAPPING_CONFIDENT_SCORE
        # say what happened: "verified" only when the physics score reaches the confidence bar
        why = (f"verified by physics: {d['why']}" if not weak else
               f"WARNING: not verified by physics (score {0.0 if top is None else top:.2f}, below "
               f"{CFG.MAPPING_CONFIDENT_SCORE}): chosen "
               + ("by its column name" if d["source"] == "named" else "as the best-scoring candidate")
               + f" although the physics tests did not confirm it; check this column. {d['why']}")
        m.choices[canon] = {"chosen": col, "candidates": [s["column"] for s in d["scores"]],
                            "why": why, "warning": weak, "scores": d["scores"], "tie": d["tie"],
                            "tied": d["tied"], "source": d["source"]}
        if d["tie"]:
            ties.append(canon)
    m.choices["_verification"] = {"chosen": "physics scores", "candidates": [], "margin": v["margin"],
                                  "min_score": v["min_score"], "location_in_file": v["location_in_file"],
                                  "ties": ties, "llm_calls": 0}
    return ties
