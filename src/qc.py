"""Standards-based quality checks, every one recorded with a state: ran, not applicable, could not run, suppressed.

A check that could not run is never counted as passed: the record says why it could not, and the decision trace
carries that record as DATA evidence.

Which checks come from where:

====================================  ===========================================  =================================
check                                 implementation                               basis
====================================  ===========================================  =================================
irradiance limits (GHI, DHI, DNI)     pvanalytics.quality.irradiance (QCRad)       Long & Dutton, BSRN QC V2.0 p.1-2
closure GHI / (DHI + DNI cos z)       pvanalytics.quality.irradiance               Long & Dutton p.3
diffuse ratio DHI / GHI               pvanalytics.quality.irradiance               Long & Dutton p.3
POA loose bound (Sa + allowance)      ours (BSRN has no POA limit)                 src.physics.POA_ALLOWANCE_W
POA tight bound (clear-sky x tol)     pvanalytics.quality.irradiance.clearsky_limits  tolerance FITTED per dataset
temperature limits                    pvanalytics.quality.weather.temperature_limits  src.physics.AIR_TEMP_C
module temperature limits             pvanalytics.quality.util.check_limits         src.physics.MODULE_TEMP_C
module temperature vs irradiance      pvanalytics.quality.weather.module_temperature_check  correlation (pvanalytics)
wind limits                           pvanalytics.quality.weather.wind_limits      src.physics.WIND_M_S
stale (stuck) values per channel      pvanalytics.quality.gaps.stale_values_diff   pvanalytics defaults
clipping                              pvanalytics.features.clipping.levels         pvanalytics defaults
data shifts in daily output           pvanalytics.quality.data_shifts              pvanalytics (ruptures)
performance ratio per row             ours                                         src.physics.PR_MIN / PR_MAX
====================================  ===========================================  =================================

None of the thresholds here is fitted to any dataset except the two marked FITTED, which are passed in from that
dataset's own parameter store.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import pvlib

from src import physics as PH

RAN, NOT_APPLICABLE, COULD_NOT_RUN, SUPPRESSED = "ran", "not applicable", "could not run", "suppressed"
QUARANTINE, SUSPECT, CLAMP, REPORT = "quarantine", "suspect", "clamp", "report"
LIB, OURS = "pvanalytics", "ours"
# quality_flag vocabulary for the checks defined here (src.cleaning.record keeps outage rows out of ratio_low)
STUCK_IRRADIANCE, NIGHT_POWER, OUTAGE = "stuck_sensor:irradiance", "night_power", "outage"


@dataclass
class Check:
    name: str
    state: str                       # ran | not applicable | could not run | suppressed
    reason: str
    source: str                      # pvanalytics | ours
    basis: str                       # citation or the physics constant it rests on
    action: str = QUARANTINE         # what a hit does: quarantine | suspect | clamp | report
    rule: Optional[str] = None       # quality_flag vocabulary entry when the action quarantines
    n_evaluated: int = 0
    n_flagged: int = 0
    mask: Optional[pd.Series] = field(default=None, repr=False)

    def record(self) -> dict:
        d = asdict(self)
        d.pop("mask")
        d["flag_rate"] = round(self.n_flagged / self.n_evaluated, 6) if self.n_evaluated else None
        return d


def _ran(name, source, basis, mask: pd.Series, evaluated: pd.Series, action=QUARANTINE, rule=None, reason=""):
    mask = mask.fillna(False).astype(bool) & evaluated
    return Check(name, RAN, reason, source, basis, action, rule, int(evaluated.sum()), int(mask.sum()), mask)


def _skip(name, state, reason, source, basis, action=QUARANTINE, rule=None):
    return Check(name, state, reason, source, basis, action, rule)


# --------------------------------------------------------------------------- geometry
def extraterrestrial(times) -> np.ndarray:
    """Sa, extraterrestrial normal irradiance (W/m²) at each timestamp. Depends on the date alone: needs no location."""
    doy = pd.DatetimeIndex(pd.to_datetime(np.asarray(times))).dayofyear
    return np.asarray(pvlib.irradiance.get_extra_radiation(doy), float)


def zenith(times, lat: float, lon: float, utc_offset_hours: float) -> np.ndarray:
    """Apparent solar zenith (degrees) for naive local times at a fixed UTC offset."""
    from src.solar import solar_position
    return solar_position(pd.DatetimeIndex(pd.to_datetime(np.asarray(times))), lat, lon, utc_offset_hours,
                          altitude=0.0)["zenith"].to_numpy()


# --------------------------------------------------------------------------- irradiance
def irradiance_checks(values: dict[str, pd.Series], kinds: dict[str, str], times: pd.Series,
                      zen: Optional[np.ndarray], *, clearsky_poa: Optional[np.ndarray] = None,
                      enhancement_tolerance: Optional[float] = None) -> list[Check]:
    """QCRad limits per component, the two comparison tests, and the POA bounds.

    ``values``: {column: series} for every irradiance column; ``kinds``: {column: ghi | poa | dhi | dni | unknown}.
    ``zen`` is None when the location could not be established: the limits that need it record could-not-run, and a
    column of any kind falls back to the loose ``Sa`` bound, which needs no location.
    """
    from pvanalytics.quality import irradiance as Q
    sa = pd.Series(extraterrestrial(times), index=times.index)
    z = pd.Series(zen, index=times.index) if zen is not None else None
    out: list[Check] = []
    cite = "Long & Dutton, BSRN recommended QC tests V2.0"
    for col, s in values.items():
        kind = kinds.get(col, "unknown")
        s = pd.to_numeric(s, errors="coerce")
        present = s.notna()
        # lower bound: identical for every component and both kinds; needs nothing but the value
        below = s < PH.IRRADIANCE_LB_PHYSICAL
        out.append(_ran(f"{col}: below the physical lower bound", OURS, f"{cite} p.1: -4 W/m²", below, present,
                        QUARANTINE, f"irradiance_below_lb:{col}",
                        "below -4 W/m² is bad data; -4 to 0 is radiometer thermal offset"))
        neg = (s < 0) & (s >= PH.IRRADIANCE_LB_PHYSICAL)
        out.append(_ran(f"{col}: thermal-offset negatives clamped to 0", OURS, f"{cite} p.1", neg, present, CLAMP,
                        None, "the one permitted clip"))
        if kind in ("ghi", "dhi", "dni"):
            fn = {"ghi": Q.check_ghi_limits_qcrad, "dhi": Q.check_dhi_limits_qcrad, "dni": Q.check_dni_limits_qcrad}[kind]
            if z is None:
                for lim in ("physically possible", "extremely rare"):
                    out.append(_skip(f"{col}: {kind.upper()} {lim} limit", COULD_NOT_RUN,
                                     "needs solar zenith; the site location could not be established", LIB, cite))
            else:
                ok_p = fn(s, z, sa, limits="physical")
                ok_e = fn(s, z, sa, limits="extreme")
                upper_p = ~ok_p & (s >= PH.IRRADIANCE_LB_PHYSICAL)
                out.append(_ran(f"{col}: {kind.upper()} physically possible limit", LIB, f"{cite} p.1", upper_p, present,
                                QUARANTINE, f"qcrad_physical:{col}"))
                out.append(_ran(f"{col}: {kind.upper()} extremely rare limit", LIB, f"{cite} p.2", ~ok_e & ok_p, present,
                                SUSPECT, None, "suspect, not certainly wrong: reported, not quarantined"))
        elif kind == "poa":
            loose = s > sa + PH.POA_ALLOWANCE_W
            out.append(_ran(f"{col}: POA above Sa + {PH.POA_ALLOWANCE_W:g} W/m²", OURS,
                            "no unconcentrated surface exceeds Sa beyond cloud-edge enhancement (src.physics)",
                            loose, present, QUARANTINE, f"poa_above_sa:{col}"))
            if clearsky_poa is None or enhancement_tolerance is None:
                out.append(_skip(f"{col}: POA above clear-sky x tolerance", COULD_NOT_RUN,
                                 "needs tilt, azimuth and location (clear-sky transposition) and this dataset's fitted "
                                 "cloud-enhancement tolerance", LIB, "pvanalytics clearsky_limits", SUSPECT))
            else:
                cs = pd.Series(clearsky_poa, index=times.index)
                ok = Q.clearsky_limits(s.clip(lower=0), cs, csi_max=enhancement_tolerance)
                ev = present & (cs > 0)
                out.append(_ran(f"{col}: POA above clear-sky x tolerance", LIB,
                                f"clear-sky POA x {enhancement_tolerance:.3f} (tolerance FITTED to this dataset)",
                                ~ok, ev, SUSPECT, None, "cloud-edge enhancement is real: reported, not quarantined"))
        else:
            loose = s > sa + PH.POA_ALLOWANCE_W
            out.append(_ran(f"{col}: above Sa + {PH.POA_ALLOWANCE_W:g} W/m² (kind unknown: loose bound only)", OURS,
                            "src.physics.POA_ALLOWANCE_W", loose, present, QUARANTINE, f"irradiance_above_sa:{col}"))
            out.append(_skip(f"{col}: QCRad component limit", NOT_APPLICABLE,
                             "the column could not be identified as GHI, DHI, DNI or POA", LIB, cite))

    by_kind = {k: c for c, k in kinds.items() if c in values}
    have = {k for k in by_kind if k in ("ghi", "dhi", "dni")}
    for name, need in (("closure GHI / (DHI + DNI cos z)", {"ghi", "dhi", "dni"}), ("diffuse ratio DHI / GHI", {"ghi", "dhi", "dni"})):
        if not need <= have:
            missing = ", ".join(sorted(need - have)).upper()
            out.append(_skip(name, COULD_NOT_RUN, f"needs GHI, DHI and DNI; {missing} not in this dataset", LIB,
                             f"{cite} p.3"))
        elif z is None:
            out.append(_skip(name, COULD_NOT_RUN, "needs solar zenith; the site location could not be established",
                             LIB, f"{cite} p.3"))
    if {"ghi", "dhi", "dni"} <= have and z is not None:
        g, d, n = (pd.to_numeric(values[by_kind[k]], errors="coerce") for k in ("ghi", "dhi", "dni"))
        comp, diff = Q.check_irradiance_consistency_qcrad(z, g, d, n, outside_domain=np.nan)
        comp_dom, diff_dom = comp.notna(), diff.notna()
        out.append(_ran("closure GHI / (DHI + DNI cos z)", LIB, f"{cite} p.3", comp_dom & (comp == False),  # noqa: E712
                        comp_dom, QUARANTINE, "qcrad_closure",
                        "only where DHI + DNI cos z > 50 W/m² and zenith < 93°"))
        out.append(_ran("diffuse ratio DHI / GHI", LIB, f"{cite} p.3", diff_dom & (diff == False),  # noqa: E712
                        diff_dom, QUARANTINE, "qcrad_diffuse_ratio", "only where GHI > 50 W/m² and zenith < 93°"))
    return out


def location_free_flags(df: pd.DataFrame, kind: str) -> dict[str, pd.Series]:
    """The quarantining irradiance checks that need no location: below -4 W/m², and above Sa + allowance at that date
    (the loose bound, valid for any kind). Returned as ``{rule: mask}`` for the cleaner's ``extra_flags``."""
    g = pd.to_numeric(df["irradiance"], errors="coerce")
    sa = pd.Series(extraterrestrial(df["timestamp"]), index=df.index)
    tag = "poa_above_sa" if kind == "poa" else "irradiance_above_sa"
    return {"irradiance_below_lb:irradiance": g < PH.IRRADIANCE_LB_PHYSICAL,
            f"{tag}:irradiance": g > sa + PH.POA_ALLOWANCE_W}


# --------------------------------------------------------------------------- weather channels
def weather_checks(df: pd.DataFrame, irradiance: Optional[pd.Series], dominant_minutes: Optional[float]) -> list[Check]:
    from pvanalytics.quality import gaps, weather
    from pvanalytics.quality.util import check_limits
    out: list[Check] = []
    spec = {"ambient_temp": (weather.temperature_limits, PH.AIR_TEMP_C, "src.physics.AIR_TEMP_C (world records)"),
            "wind_speed": (weather.wind_limits, PH.WIND_M_S, "src.physics.WIND_M_S (world record gust)")}
    for col, (fn, lim, basis) in spec.items():
        if col not in df:
            out.append(_skip(f"{col}: physical limits", NOT_APPLICABLE, f"no {col} column", LIB, basis))
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        ok = fn(s, limits=lim)
        out.append(_ran(f"{col}: physical limits", LIB, basis, ~ok, s.notna(), QUARANTINE, f"bound_violation:{col}"))
    if "module_temp" in df:
        s = pd.to_numeric(df["module_temp"], errors="coerce")
        ok = check_limits(s, PH.MODULE_TEMP_C[0], PH.MODULE_TEMP_C[1], inclusive_lower=True, inclusive_upper=True)
        out.append(_ran("module_temp: physical limits", LIB, "src.physics.MODULE_TEMP_C", ~ok, s.notna(), QUARANTINE,
                        "bound_violation:module_temp"))
        if irradiance is not None:
            try:
                fine = bool(weather.module_temperature_check(s.where(s.notna()), irradiance.where(irradiance.notna())))
                out.append(Check("module_temp tracks irradiance", RAN,
                                 "correlated as a module temperature must be" if fine else
                                 "does NOT correlate with irradiance: likely mis-mapped or not a module sensor",
                                 LIB, "pvanalytics module_temperature_check", REPORT, None, int(s.notna().sum()),
                                 0 if fine else int(s.notna().sum())))
            except Exception as exc:  # noqa: BLE001
                out.append(_skip("module_temp tracks irradiance", COULD_NOT_RUN, f"{type(exc).__name__}: {exc}", LIB,
                                 "pvanalytics module_temperature_check", REPORT))
    else:
        out.append(_skip("module_temp: physical limits", NOT_APPLICABLE, "no module temperature column", LIB,
                         "src.physics.MODULE_TEMP_C"))
    chans = [c for c in ("irradiance", "ambient_temp", "wind_speed", "module_temp") if c in df]
    for c in chans:
        s = pd.to_numeric(df[c], errors="coerce")
        if c == "irradiance":                        # long runs of zero at night are not a stuck sensor
            s = s.where(s > 0)
        if s.notna().sum() < 12:
            out.append(_skip(f"{c}: stale values", COULD_NOT_RUN, "fewer than 12 values", LIB,
                             "pvanalytics stale_values_diff", SUSPECT))
            continue
        st = gaps.stale_values_diff(s.dropna())
        mask = pd.Series(False, index=df.index)
        mask.loc[st.index] = st.to_numpy()
        if c == "irradiance":
            # irradiance is the input every forecast leans on: a sunlit value frozen for a window is not the sky, so
            # the rows the check detects are the rows that leave training (detection and exclusion are one mask)
            out.append(_ran(f"{c}: stale values", LIB, "pvanalytics stale_values_diff (window 6)", mask, s.notna(),
                            QUARANTINE, STUCK_IRRADIANCE, "sunlit irradiance repeating exactly: quarantined"))
        else:
            out.append(_ran(f"{c}: stale values", LIB, "pvanalytics stale_values_diff (window 6)", mask, s.notna(),
                            SUSPECT, None, "reported, kept in training: one secondary channel repeating while "
                                           "irradiance and power still vary leaves the row's main input and target "
                                           "intact; the stuck-sensor rule quarantines when two or more channels "
                                           "repeat together"))
    return out


# --------------------------------------------------------------------------- power
def power_checks(df: pd.DataFrame, capacity_w: Optional[float], irradiance_kind: str,
                 dominant_minutes: Optional[float], zen: Optional[np.ndarray] = None) -> list[Check]:
    from pvanalytics.features import clipping
    from pvanalytics.quality import data_shifts
    out: list[Check] = []
    p = pd.to_numeric(df["power"], errors="coerce")
    g = pd.to_numeric(df["irradiance"], errors="coerce") if "irradiance" in df else None
    out.append(_ran("power below 0", OURS, "maximum power point power is non-negative", p < 0, p.notna(), QUARANTINE,
                    "bound_violation:power"))
    out += night_and_outage_checks(p, g, capacity_w, zen)
    if capacity_w is None:
        out.append(_skip("performance ratio within physical range", COULD_NOT_RUN,
                         "capacity could not be established on any rung of the capacity ladder", OURS,
                         "src.physics.PR_MIN / PR_MAX"))
    elif g is None:
        out.append(_skip("performance ratio within physical range", COULD_NOT_RUN, "no irradiance column", OURS,
                         "src.physics.PR_MIN / PR_MAX"))
    else:
        pr = performance_ratio_rows(p, g, capacity_w)
        sunlit = g >= PH.COMPARISON_MIN_W
        out.append(_ran("performance ratio above PR_MAX", OURS, f"PR > {PH.PR_MAX} (src.physics)", pr > PH.PR_MAX,
                        sunlit & pr.notna(), QUARANTINE, "pr_above_max",
                        "PR form as given by NREL/TP-5200-57991 (IEC 61724 text not read); in-plane only when the "
                        "irradiance column is POA"
                        if irradiance_kind == "poa" else "irradiance is not POA: PR here is referenced to "
                                                         f"{irradiance_kind.upper()}, not the IEC in-plane quantity"))
    if dominant_minutes and p.notna().sum() >= 50:
        try:
            idx = pd.DatetimeIndex(df["timestamp"])
            s = pd.Series(p.to_numpy(), index=idx).dropna()
            s = s[~s.index.duplicated() & (s > 0)]          # sunlit output only: night zeros are not a clip level
            cl = clipping.levels(s)
            mask = pd.Series(False, index=df.index)
            pos = idx.get_indexer(cl.index)
            mask.iloc[pos[pos >= 0]] = cl.to_numpy()[pos >= 0]
            out.append(_ran("inverter clipping", LIB, "pvanalytics clipping.levels", mask, p.notna(), SUSPECT, None,
                            "clipped rows understate the array; reported, not quarantined"))
        except Exception as exc:  # noqa: BLE001
            out.append(_skip("inverter clipping", COULD_NOT_RUN, f"{type(exc).__name__}: {exc}", LIB,
                             "pvanalytics clipping.levels", SUSPECT))
    else:
        out.append(_skip("inverter clipping", COULD_NOT_RUN, "needs a regular interval and at least 50 power values",
                         LIB, "pvanalytics clipping.levels", SUSPECT))
    daily = pd.Series(p.to_numpy(), index=pd.DatetimeIndex(df["timestamp"])).clip(lower=0).resample("D").sum(min_count=1)
    daily = daily.dropna()
    if len(daily) >= 60:                              # ruptures needs a season of days to call a shift
        try:
            shifts = data_shifts.detect_data_shifts(daily)
            n = int(shifts.sum())
            out.append(Check("data shift in daily output", RAN, f"{n} change point(s) in daily energy", LIB,
                             "pvanalytics detect_data_shifts", REPORT, None, len(daily), n))
        except Exception as exc:  # noqa: BLE001
            out.append(_skip("data shift in daily output", COULD_NOT_RUN, f"{type(exc).__name__}: {exc}", LIB,
                             "pvanalytics detect_data_shifts", REPORT))
    else:
        out.append(_skip("data shift in daily output", COULD_NOT_RUN, f"{len(daily)} days; needs at least 60", LIB,
                         "pvanalytics detect_data_shifts", REPORT))
    return out


def night_and_outage_checks(p: pd.Series, g: Optional[pd.Series], capacity_w: Optional[float],
                            zen: Optional[np.ndarray]) -> list[Check]:
    """Two physics rules on power, each its own quality_flag so the report counts them apart.

    night power  power > NIGHT_POWER_TOLERANCE_FRACTION x reference while the sun is below NIGHT_SUN_ELEVATION_DEG
    outage       power under PR_MIN of the array's output at that irradiance, at >= OUTAGE_MIN_IRRADIANCE_W

    The reference power is the nameplate; without one, the file's own 99th-percentile power (stated in the record)."""
    out: list[Check] = []
    pos = p[p > 0]
    if capacity_w:
        ref, ref_from = float(capacity_w), f"nameplate {capacity_w:,.0f} W"
    elif len(pos):
        ref, ref_from = float(pos.quantile(0.99)), "the file's own 99th-percentile power (no nameplate)"
    else:
        ref, ref_from = None, ""
    night_name = f"power with the sun below {PH.NIGHT_SUN_ELEVATION_DEG:g}°"
    if zen is None:
        out.append(_skip(night_name, COULD_NOT_RUN, "needs solar elevation; the site location could not be established",
                         OURS, "src.physics.NIGHT_SUN_ELEVATION_DEG", QUARANTINE, NIGHT_POWER))
    elif ref is None:
        out.append(_skip(night_name, COULD_NOT_RUN, "no positive power to set the tolerance from", OURS,
                         "src.physics.NIGHT_POWER_TOLERANCE_FRACTION", QUARANTINE, NIGHT_POWER))
    else:
        tol = PH.NIGHT_POWER_TOLERANCE_FRACTION * ref
        dark = pd.Series(90.0 - np.asarray(zen, float) < PH.NIGHT_SUN_ELEVATION_DEG, index=p.index)
        out.append(_ran(night_name, OURS, f"src.physics: elevation < {PH.NIGHT_SUN_ELEVATION_DEG:g}° (end of civil "
                        f"twilight), power > {PH.NIGHT_POWER_TOLERANCE_FRACTION:.0%} of {ref_from} = {tol:,.1f} W",
                        p > tol, dark & p.notna(), QUARANTINE, NIGHT_POWER,
                        "no light to convert: a meter or timestamp fault. Small night readings (standby draw is "
                        "negative, a zero offset sits far below the tolerance) are not flagged"))
    out_name = f"outage: near-zero power at >= {PH.OUTAGE_MIN_IRRADIANCE_W:g} W/m²"
    if g is None or ref is None:
        out.append(_skip(out_name, COULD_NOT_RUN, "needs irradiance and a reference power", OURS,
                         "src.physics.PR_MIN", QUARANTINE, OUTAGE))
    else:
        high = g >= PH.OUTAGE_MIN_IRRADIANCE_W
        expected = ref * g / PH.G_STC_W_M2
        out.append(_ran(out_name, OURS, f"src.physics: power < PR_MIN {PH.PR_MIN:g} x {ref_from} x G / "
                        f"{PH.G_STC_W_M2:g} W/m², at G >= {PH.OUTAGE_MIN_IRRADIANCE_W:g} W/m²",
                        p < PH.PR_MIN * expected, high & p.notna(), QUARANTINE, OUTAGE,
                        "the array is not producing while the sun is high (outage, trip, disconnected string): "
                        "counted apart from ratio_low"))
    return out


# --------------------------------------------------------------------------- performance ratio
def performance_ratio_rows(power_w: pd.Series, irradiance_w_m2: pd.Series, capacity_w: float) -> pd.Series:
    """PR of each row: (P / P0) / (G / G_STC). NaN where irradiance is below the comparison floor."""
    g = pd.to_numeric(irradiance_w_m2, errors="coerce")
    pr = (pd.to_numeric(power_w, errors="coerce") / capacity_w) / (g / PH.G_STC_W_M2)
    return pr.where(g >= PH.COMPARISON_MIN_W)


def performance_ratio(power_w, irradiance_w_m2, capacity_w: float, *, module_temp_c=None,
                      gamma_per_c: Optional[float] = None) -> dict:
    """Performance ratio over a period, and its temperature-corrected form.

    PR = sum(P) / (P0 x sum(G) / G_STC); temperature-corrected PR divides each rated-output term by
    (1 + gamma (T_mod - 25 °C)). The form is taken from Dierauf et al., "Weather-Corrected Performance Ratio",
    NREL/TP-5200-57991 (2013), which presents it as the IEC 61724 performance ratio. The standard's own text was NOT
    read, so no clause of it is cited and conformance to it is not claimed (``iec_text_verified: False``).
    """
    p = pd.to_numeric(pd.Series(power_w), errors="coerce").to_numpy(float)
    g = pd.to_numeric(pd.Series(irradiance_w_m2), errors="coerce").to_numpy(float)
    ok = np.isfinite(p) & np.isfinite(g) & (g >= PH.COMPARISON_MIN_W)
    ref = capacity_w * g[ok] / PH.G_STC_W_M2
    out = {"pr": float(p[ok].sum() / ref.sum()) if ok.any() else None, "n_rows": int(ok.sum()),
           "definition": "sum(P) / (P0 x sum(G) / G_STC)", "iec_text_verified": False}
    if module_temp_c is not None and gamma_per_c is not None:
        t = pd.to_numeric(pd.Series(module_temp_c), errors="coerce").to_numpy(float)
        okt = ok & np.isfinite(t)
        ref_t = capacity_w * g[okt] / PH.G_STC_W_M2 * (1 + gamma_per_c * (t[okt] - PH.T_STC_C))
        out["pr_temperature_corrected"] = float(p[okt].sum() / ref_t.sum()) if okt.any() else None
    return out
