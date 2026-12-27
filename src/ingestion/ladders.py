"""The ladders: every derived quantity has methods ordered best to crudest. Walk down until one works, record the rung.

Every ladder returns a ``Rung``: the value (or None), its confidence interval, the rung reached, the method, the row
count, and why higher rungs were not used. Nothing here reads another dataset's parameters: the only inputs are this
dataset's rows, PHYSICS (src.physics) and CONFIG (src.config).

=====================  =======================================================================================
ladder                 rungs, best first
=====================  =======================================================================================
capacity               stated in the file -> STC extrapolation P = a G + b G (Tmod - 25), capacity = 1000 a (only
                       when its gamma is physical; else the STC RATIO OF SUMS with gamma assumed, its range stated) ->
                       high quantile of P / G x 1000 -> none (PR checks skipped, said so)
temperature coeff      fit with module temperature -> fit with cell temperature estimated from ambient (Faiman),
                       marked estimated -> none (no thermal term: reduced model)
location               in the file -> inferred from the clear-day irradiance envelope -> none (solar-geometry checks
                       skipped; data-derived bounds only)
irradiance type        stated by the column name -> inferred from the envelope fit (POA exceeds clear-sky GHI at
                       tilt) -> unknown (loose Sa bound only)
daylight window        solar geometry -> the dataset's own irradiance distribution (pvanalytics) -> non-zero power
model                  full feature set -> irradiance only -> PVWatts physics chain (needs no training)
=====================  =======================================================================================
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from src import physics as PH
from src.config import CFG
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, POWER, TIMESTAMP, WIND_SPEED, normalize_name


@dataclass
class Rung:
    ladder: str
    rung: str                        # the rung reached, in words
    level: int                       # 1 = best
    value: Any = None
    ci: Optional[list] = None
    method: str = ""
    n_rows: int = 0
    tried: list = field(default_factory=list)     # higher rungs and why each could not be used
    extra: dict = field(default_factory=dict)

    def record(self) -> dict:
        d = asdict(self)
        if isinstance(d["value"], (np.floating, np.integer)):
            d["value"] = d["value"].item()
        return d


def _ci(samples) -> Optional[list]:
    a = np.asarray([x for x in samples if x is not None and np.isfinite(x)], float)
    if len(a) < 10:
        return None
    return [float(np.quantile(a, CFG.FIT_CI[0])), float(np.quantile(a, CFG.FIT_CI[1]))]


def _day_bootstrap(df: pd.DataFrame, fn, n: int = None) -> list:
    """Resample whole days (rows within a day are not independent) and re-run ``fn``."""
    n = n or CFG.FIT_BOOTSTRAP
    days = df[TIMESTAMP].dt.normalize()
    uniq = days.unique()
    if len(uniq) < 3:
        return []
    rng = np.random.default_rng(CFG.RANDOM_SEED)
    groups = {d: idx for d, idx in df.groupby(days).groups.items()}
    out = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sub = df.loc[np.concatenate([groups[d] for d in pick])]
        try:
            out.append(fn(sub))
        except Exception:  # noqa: BLE001  (a resample too thin to fit)
            out.append(None)
    return out


# --------------------------------------------------------------------------- sampling
def dominant_minutes(t: pd.Series) -> Optional[float]:
    d = pd.to_datetime(t).diff().dt.total_seconds().div(60).dropna()
    d = d[d > 0]
    return float(d.mode().iloc[0]) if len(d) else None


# --------------------------------------------------------------------------- capacity + temperature coefficient
CAPACITY_ALIASES = ("capacity", "ratedcapacity", "ratedpower", "prated", "pnom", "nameplate", "kwp", "wp",
                    "dccapacity", "systemsize")


def _stated_capacity(raw: pd.DataFrame) -> Optional[tuple[float, str]]:
    for c in raw.columns:
        n = normalize_name(c)
        base = n.replace("kw", "").replace("w", "") if n not in CAPACITY_ALIASES else n
        if n in CAPACITY_ALIASES or base in CAPACITY_ALIASES or any(n.startswith(a) for a in CAPACITY_ALIASES):
            v = pd.to_numeric(raw[c], errors="coerce").dropna()
            if len(v) and v.nunique() == 1 and v.iloc[0] > 0:
                val = float(v.iloc[0]) * (1000.0 if "kw" in n else 1.0)
                return val, str(c)
    return None


def _stc_fit(sub: pd.DataFrame, temp_col: str) -> tuple[float, float]:
    """Robust (Huber) fit of P = a G + b G (T - 25); returns (capacity = 1000 a, gamma = b / a)."""
    g = sub[IRRADIANCE].to_numpy(float)
    X = np.column_stack([g, g * (sub[temp_col].to_numpy(float) - PH.T_STC_C)])
    a, b = huber_irls(X, sub[POWER].to_numpy(float))
    return a * PH.G_STC_W_M2, b / a


def _stc_ratio(sub: pd.DataFrame, temp_col: str, gamma: float) -> float:
    """Capacity as a RATIO OF SUMS: sum P / sum (G / 1000 x (1 + gamma (T - 25))). Power is linear in irradiance, so a
    record averaged to 15 or 60 min keeps this ratio (a mean of P over a mean of G), where a peak or a quantile of P is
    flattened by the averaging. The temperature term uses each row's mean temperature: what averaging hides is the
    within-row covariance of G and T, a second-order term."""
    g = sub[IRRADIANCE].to_numpy(float)
    den = np.sum(g / PH.G_STC_W_M2 * (1.0 + gamma * (sub[temp_col].to_numpy(float) - PH.T_STC_C)))
    return float(np.sum(sub[POWER].to_numpy(float)) / den) if den > 0 else float("nan")


def huber_irls(X: np.ndarray, y: np.ndarray, k: float = 1.345, iters: int = 50) -> np.ndarray:
    """Huber M-estimate by iteratively reweighted least squares (k = 1.345: 95 % efficiency at the normal, the
    textbook constant). numpy only: statsmodels' compiled modules are blocked on some locked-down machines."""
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-9
        u = np.abs(r / s)
        w = np.where(u <= k, 1.0, k / np.maximum(u, 1e-12))
        sw = np.sqrt(w)
        new = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(new, beta, rtol=1e-8, atol=1e-10):
            beta = new
            break
        beta = new
    return beta


def _sunlit(can: pd.DataFrame, daylight: Optional[pd.Series]) -> pd.DataFrame:
    ok = can[POWER].notna() & can[IRRADIANCE].notna() & (can[IRRADIANCE] >= PH.COMPARISON_MIN_W) & (can[POWER] > 0)
    if daylight is not None:
        ok &= daylight.reindex(can.index).fillna(False).astype(bool)
    if "quality_flag" in can:
        ok &= can["quality_flag"].fillna("") == ""
    return can.loc[ok]


def cell_temperature_estimate(can: pd.DataFrame) -> Optional[pd.Series]:
    """Faiman cell/module temperature from ambient (and wind if present): an ESTIMATE, recorded as such."""
    if AMBIENT_TEMP not in can:
        return None
    import pvlib
    ws = can[WIND_SPEED] if WIND_SPEED in can else pd.Series(1.0, index=can.index)
    u0, u1 = CFG.FAIMAN_U0_U1
    return pd.Series(pvlib.temperature.faiman(can[IRRADIANCE].to_numpy(float), can[AMBIENT_TEMP].to_numpy(float),
                                              ws.fillna(ws.median() if ws.notna().any() else 1.0).to_numpy(float),
                                              u0, u1), index=can.index)


def capacity_and_gamma(raw: pd.DataFrame, can: pd.DataFrame, daylight: Optional[pd.Series] = None,
                       start_level: int = 1) -> tuple[Rung, Rung]:
    """The capacity ladder and the temperature-coefficient ladder (they share the STC fit).

    ``start_level`` > 1 skips rungs above it: ADAPT uses it when ASSESS diagnosed the capacity as wrong.
    """
    cap_tried, gam_tried = [], []
    sun = _sunlit(can, daylight)
    temp_col, temp_kind = None, None
    if MODULE_TEMP in sun and sun[MODULE_TEMP].notna().sum() >= CFG.STC_FIT_MIN_ROWS:
        temp_col, temp_kind = MODULE_TEMP, "measured module temperature"
    else:
        gam_tried.append("rung 1 (fit with module temperature): no module temperature column"
                         if MODULE_TEMP not in can else "rung 1: too few module temperature values")
        est = cell_temperature_estimate(sun) if len(sun) else None
        if est is not None:
            sun = sun.assign(_t_est=est)
            temp_col, temp_kind = "_t_est", "cell temperature ESTIMATED from ambient (Faiman)"
        else:
            gam_tried.append("rung 2 (cell temperature from ambient): no ambient temperature column")

    gamma_rung = Rung("temperature coefficient", "none: no thermal term (reduced model)", 3, None, None,
                      "not derivable", 0, gam_tried)
    stated = _stated_capacity(raw) if start_level <= 1 else None
    if stated:
        cap = Rung("capacity", "stated in the file", 1, stated[0], None, f"column '{stated[1]}' (constant)", len(raw))
    else:
        cap = None
        if start_level <= 1:
            cap_tried.append("rung 1 (stated): no capacity column in the file")

    if temp_col is not None and len(sun):
        top = sun.loc[sun[IRRADIANCE] >= sun[IRRADIANCE].quantile(CFG.STC_FIT_TOP_QUANTILE)].dropna(subset=[temp_col])
        if len(top) >= CFG.STC_FIT_MIN_ROWS:
            c0, g0 = _stc_fit(top, temp_col)
            boots = _day_bootstrap(top, lambda s: _stc_fit(s, temp_col))
            cap_ci = _ci([b[0] for b in boots if b])
            gam_ci = _ci([b[1] for b in boots if b])
            lvl = 1 if temp_col == MODULE_TEMP else 2
            gamma_rung = Rung("temperature coefficient", "fit with module temperature" if lvl == 1 else
                              "fit with ESTIMATED cell temperature", lvl, g0, gam_ci,
                              f"robust fit P = a G + b G (T - 25) on irradiance >= the {CFG.STC_FIT_TOP_QUANTILE:.0%} "
                              f"quantile; gamma = b / a; {temp_kind}", len(top), gam_tried,
                              {"estimated": lvl == 2})
            glo, ghi = CFG.GAMMA_PHYSICAL_RANGE
            physical = glo <= g0 <= ghi
            if not physical:              # the fit is not physical: neither its gamma nor its capacity is used
                gam_tried.append(f"fit gave gamma {g0:+.4f} /°C, outside the physical range [{glo}, {ghi}] (CONFIG): "
                                 "rejected (module temperature rises with irradiance, so the fit is collinear)")
                gamma_rung = Rung("temperature coefficient", "none: the fit was not physical (reduced model)", 3, None,
                                  None, "not derivable", len(top), gam_tried)
            if cap is None and start_level <= 2 and c0 > 0 and physical:
                cap = Rung("capacity", "STC extrapolation", 2, c0, cap_ci,
                           f"robust fit P = a G + b G (T - 25), capacity = 1000 a; {temp_kind}", len(top), cap_tried)
            elif cap is None and start_level <= 2 and not physical:
                ga = CFG.PHYSICS_TEMP_COEFF
                c1 = _stc_ratio(top, temp_col, ga)
                boot = _ci([b for b in _day_bootstrap(top, lambda s: _stc_ratio(s, temp_col, ga))])
                at_bounds = [_stc_ratio(top, temp_col, glo), _stc_ratio(top, temp_col, ghi)]
                lo_hi = [v for v in (boot or []) + at_bounds if np.isfinite(v)]
                ci = [float(min(lo_hi)), float(max(lo_hi))] if lo_hi else None
                cap_tried.append(f"rung 2 (STC extrapolation): gamma {g0:+.4f} /°C is not physical, so its capacity "
                                 f"{c0:.0f} W is not used")
                cap = Rung("capacity", "STC ratio of sums, gamma assumed", 2, c1, ci,
                           f"sum P / sum (G/1000 x (1 + gamma (T - 25))) on irradiance >= the "
                           f"{CFG.STC_FIT_TOP_QUANTILE:.0%} quantile, gamma ASSUMED {ga} /°C; the range spans a "
                           f"day bootstrap and gamma over [{glo}, {ghi}]; a ratio of sums is unchanged by averaging "
                           f"(power is linear in irradiance); {temp_kind}", len(top), cap_tried,
                           {"gamma_assumed": ga, "bootstrap_ci": boot, "capacity_at_gamma_bounds": at_bounds,
                            "rejected_fit": {"capacity_w": c0, "gamma": g0}})
            elif cap is None:
                cap_tried.append("rung 2 (STC extrapolation): skipped on retry (ASSESS: capacity was wrong)")
        else:
            gam_tried.append(f"fit: {len(top)} top-quartile rows, needs {CFG.STC_FIT_MIN_ROWS}")
            gamma_rung.tried = gam_tried
            if cap is None:
                cap_tried.append(f"rung 2 (STC extrapolation): {len(top)} rows, needs {CFG.STC_FIT_MIN_ROWS}")
    elif cap is None:
        cap_tried.append("rung 2 (STC extrapolation): no module or ambient temperature to fit against")

    if cap is None:
        if len(sun) >= CFG.STC_FIT_MIN_ROWS:
            q = CFG.CAPACITY_HIGH_QUANTILE

            def hq(s):
                return float((s[POWER] / s[IRRADIANCE] * PH.G_STC_W_M2).quantile(q))
            cap = Rung("capacity", "high quantile of P / G x 1000", 3, hq(sun), _ci(_day_bootstrap(sun, hq)),
                       f"{q:.0%} quantile of P / G x 1000 over sunlit rows", len(sun), cap_tried)
        else:
            cap_tried.append(f"rung 3 (high quantile): {len(sun)} sunlit rows, needs {CFG.STC_FIT_MIN_ROWS}")
            cap = Rung("capacity", "none: performance-ratio checks skipped", 4, None, None, "not derivable", 0,
                       cap_tried)
    return cap, gamma_rung


# --------------------------------------------------------------------------- location + irradiance type
LAT_ALIASES = ("lat", "latitude")
LON_ALIASES = ("lon", "lng", "long", "longitude")
TILT_ALIASES = ("tilt", "surfacetilt", "arraytilt")
AZ_ALIASES = ("azimuth", "surfaceazimuth", "arrayazimuth")


# site altitude, metres: bare names are read as metres (the SI unit every PV and weather source uses); a column naming
# feet is not on this list, so it is never misread
ALT_ALIASES = ("alt", "altitude", "altitudem", "altitudemasl", "elevation", "elevationm", "elevationmasl",
               "sitealtitude", "sitealtitudem", "siteelevation", "siteelevationm", "heightasl", "heightmasl")
ALT_PLAUSIBLE_M = (-500.0, 9000.0)     # Dead Sea shore to above any inhabited place: outside it is not a site altitude


def stated_altitude(raw: pd.DataFrame) -> Optional[tuple[float, str]]:
    """(metres, column) when a recognised altitude column holds one plausible value across the file (a varying
    'elevation' column is a sun angle, not the site's); else None."""
    for c in raw.columns:
        if normalize_name(c) in ALT_ALIASES:
            v = pd.to_numeric(raw[c], errors="coerce").dropna()
            if len(v) and v.nunique() == 1 and ALT_PLAUSIBLE_M[0] <= float(v.iloc[0]) <= ALT_PLAUSIBLE_M[1]:
                return float(v.iloc[0]), str(c)
    return None


def _const(raw: pd.DataFrame, aliases) -> Optional[float]:
    for c in raw.columns:
        if normalize_name(c) in aliases:
            v = pd.to_numeric(raw[c], errors="coerce").dropna()
            if len(v) and v.nunique() == 1:
                return float(v.iloc[0])
    return None


def stated_irradiance_kind(column: str) -> Optional[str]:
    n = normalize_name(column)
    for token, kind in (("ghi", "ghi"), ("globalhorizontal", "ghi"), ("horizontal", "ghi"), ("dhi", "dhi"),
                        ("diffuse", "dhi"), ("dni", "dni"), ("directnormal", "dni"), ("poa", "poa"),
                        ("planeofarray", "poa"), ("gti", "poa"), ("tilted", "poa"), ("inplane", "poa")):
        if token in n:
            return kind
    if n in ("gt", "gpoa", "gtilt") or n.startswith("gt"):
        return "poa"
    return None


def _clear_days(t: pd.Series, g: pd.Series, minutes: float) -> pd.DataFrame:
    d = pd.DataFrame({"t": pd.to_datetime(t).to_numpy(), "g": pd.to_numeric(g, errors="coerce").to_numpy()}).dropna()
    d = d[d["g"] > PH.COMPARISON_MIN_W]
    d["day"] = d["t"].dt.normalize()
    rows = []
    for day, x in d.groupby("day"):
        if len(x) < 5:
            continue
        reg = (x["t"].diff().dt.total_seconds().dropna() == minutes * 60).mean()
        rough = np.median(np.abs(np.diff(x["g"].to_numpy(), 2))) / x["g"].mean()
        rows.append((day, len(x), reg, rough))
    if not rows:
        return d.iloc[0:0]
    s = pd.DataFrame(rows, columns=["day", "n", "reg", "rough"]).set_index("day")
    s["month"] = s.index.month
    s = s[(s["reg"] >= 0.9) & (s["n"] >= 0.9 * s.groupby("month")["n"].transform("max"))]   # vs its OWN month
    pick = s.sort_values("rough").groupby("month").head(4).index
    return d[d["day"].isin(pick)]


def location(raw: pd.DataFrame, can: pd.DataFrame, irradiance_col: str, minutes: Optional[float],
             stated_kind: Optional[str], utc_offset: Optional[float], ghi_col: Optional[str] = None,
             site_sheet: Optional[dict] = None
             ) -> tuple[Rung, Rung]:
    """Location ladder and irradiance-type ladder. Longitude is expressed as a CLOCK longitude under the file's own
    clock (UTC offset 0 when the offset is unknown): solar zenith depends on solar time only, which that fixes."""
    loc_tried, kind_tried = [], []
    lat, lon = _const(raw, LAT_ALIASES), _const(raw, LON_ALIASES)
    tilt, az = _const(raw, TILT_ALIASES), _const(raw, AZ_ALIASES)
    facts = {k: v["value"] for k, v in (site_sheet or {}).get("fields", {}).items()}
    source = "constant columns"
    if {"latitude", "longitude"} <= facts.keys() and facts.get("utc_offset_hours", utc_offset) is not None:
        lat, lon = facts["latitude"], facts["longitude"]
        tilt, az = facts.get("tilt", tilt), facts.get("azimuth", az)
        utc_offset = facts.get("utc_offset_hours", utc_offset)
        source = f"workbook sheet '{site_sheet['sheet']}'"
    if stated_kind:
        kind = Rung("irradiance type", "stated by the column name", 1, stated_kind, None,
                    f"'{irradiance_col}' names a {stated_kind.upper()} quantity", len(can))
    else:
        kind = None
        kind_tried.append(f"rung 1 (stated): '{irradiance_col}' does not name a plane")
    if lat is not None and lon is not None:
        loc = Rung("location", "in the file", 1, {"latitude": lat, "longitude": lon, "tilt": tilt, "azimuth": az,
                                                   "utc_offset_hours": utc_offset}, None, source, len(raw))
        if kind is None:
            kind = Rung("irradiance type", "unknown: loose Sa bound only", 3, "unknown", None, "", 0,
                        kind_tried + ["rung 2 (inferred): location stated, envelope fit not run"])
        return loc, kind
    loc_tried.append("rung 1 (in the file): no latitude / longitude columns")
    # A horizontal column fixes latitude without the latitude-tilt trade-off a tilted column has: fit it there first,
    # then the tilt of the modelling (plane-of-array) column with that latitude held.
    horizontal = ghi_col if ghi_col in can else (irradiance_col if stated_kind == "ghi" else None)
    fit = envelope_fit(can[TIMESTAMP], can[horizontal if horizontal else irradiance_col], minutes,
                       force_ghi=horizontal is not None)
    if fit.get("ok") and horizontal and horizontal != irradiance_col and stated_kind != "ghi":
        tfit = envelope_fit(can[TIMESTAMP], can[irradiance_col], minutes, fixed_lat=fit["best"]["lat"],
                            fixed_lon=fit["best"]["lon_clock"])
        if tfit.get("ok"):
            fit["best"]["tilt"] = tfit["best"]["tilt"]
            fit["region"]["tilt"] = tfit["region"]["tilt"]
            fit["poa_evidence"], fit["ghi_rmse_ratio"] = tfit["poa_evidence"], tfit["ghi_rmse_ratio"]
    if fit.get("ok") and not horizontal:
        # A tilted column alone cannot separate latitude from tilt: the joint optimum can sit degrees away from the
        # truth with a narrow 5 % region (SYNTHETIC site A: -42.5 deg against -33.9). Not accepted as a location;
        # the irradiance-type evidence from the same fit is still used.
        b = fit["best"]
        loc_tried.append(f"rung 2 (envelope): a tilted column alone fits latitude {b['lat']:g} deg with tilt "
                         f"{b['tilt']:g} deg, but latitude and tilt trade off on a tilted plane, so the latitude is not "
                         "established (a horizontal irradiance column would fix it)")
        if kind is None:
            k = "poa" if fit["poa_evidence"] else "ghi"
            kind = Rung("irradiance type", "inferred from the envelope fit", 2, k, None,
                        f"tilt {b['tilt']:g}° fits {fit['ghi_rmse_ratio']:.2f}x better than horizontal"
                        if k == "poa" else "a horizontal plane fits as well as any tilt", fit["n_samples"], kind_tried)
        return Rung("location", "none: solar-geometry checks skipped, data-derived bounds only", 3, None, None, "", 0,
                    loc_tried, {"rejected_fit": b}), kind
    if fit.get("ok"):
        best = fit["best"]
        how = f"latitude from the horizontal column '{horizontal}' (no latitude-tilt trade-off)"
        loc = Rung("location", "inferred from the clear-day irradiance envelope", 2,
                   {"latitude": best["lat"], "longitude": best["lon_clock"], "tilt": best["tilt"],
                    "azimuth": best["azimuth"], "utc_offset_hours": 0.0, "longitude_is_clock_longitude": True},
                   fit["region"]["lat"], f"Ineichen clear-sky envelope, free scale; {how}",
                   fit["n_samples"], loc_tried, {"fit": fit, "latitude_tilt_degenerate": not horizontal})
        if kind is None:
            k = "poa" if fit["poa_evidence"] else "ghi"
            kind = Rung("irradiance type", "inferred from the envelope fit", 2, k, None,
                        f"tilt {best['tilt']:g}° fits {fit['ghi_rmse_ratio']:.2f}x better than horizontal"
                        if k == "poa" else "a horizontal plane fits as well as any tilt", fit["n_samples"], kind_tried)
        return loc, kind
    loc_tried.append(f"rung 2 (envelope): {fit.get('why')}")
    kind_tried.append("rung 2 (inferred): needs the envelope fit, which did not establish the geometry")
    loc = Rung("location", "none: solar-geometry checks skipped, data-derived bounds only", 3, None, None, "", 0,
               loc_tried)
    if kind is None:
        kind = Rung("irradiance type", "unknown: loose Sa bound only", 3, "unknown", None, "", 0, kind_tried)
    return loc, kind


def envelope_fit(t: pd.Series, g: pd.Series, minutes: Optional[float], force_ghi: bool = False,
                 fixed_lat: Optional[float] = None, fixed_lon: Optional[float] = None) -> dict:
    """Latitude, tilt and clock longitude from the shape of clear days (free scale absorbs calibration/turbidity)."""
    from src.solar import clear_components, poa_from_components, solar_position
    if not minutes:
        return {"ok": False, "why": "no regular sampling interval"}
    cd = _clear_days(t, g, minutes)
    n_days = int(cd["day"].nunique()) if len(cd) else 0
    if n_days < CFG.ENVELOPE_MIN_CLEAR_DAYS:
        return {"ok": False, "why": f"{n_days} clear days, needs {CFG.ENVELOPE_MIN_CLEAR_DAYS}"}
    times, obs = cd["t"], cd["g"].to_numpy(float)
    # clock longitude from solar noon: the irradiance-weighted time of day on clear days (UTC offset taken as 0)
    hrs = times.dt.hour + times.dt.minute / 60 + minutes / 120.0
    import pvlib
    eot = pvlib.solarposition.equation_of_time_spencer71(times.dt.dayofyear.to_numpy()) / 60.0
    centroid = float(np.average(hrs - 0, weights=obs))
    lon_clock = float((12.0 - centroid - float(np.mean(eot))) * 15.0)
    lon_clock = ((lon_clock + 180) % 360) - 180
    lats = np.arange(*CFG.ENVELOPE_LAT_GRID[:2], CFG.ENVELOPE_LAT_GRID[2])
    lats = np.append(lats, CFG.ENVELOPE_LAT_GRID[1])
    if fixed_lat is not None:
        lats = np.array([fixed_lat])
    if fixed_lon is not None:
        lon_clock = fixed_lon
    tilts = [0.0] if force_ghi else list(np.arange(CFG.ENVELOPE_TILT_GRID[0], CFG.ENVELOPE_TILT_GRID[1] + 1e-9,
                                                   CFG.ENVELOPE_TILT_GRID[2]))
    doy = pd.DatetimeIndex(times).dayofyear
    extra = pvlib.irradiance.get_extra_radiation(doy)

    def scan(lat_values, tilt_values, lon, tls):
        rows = []
        for lat in lat_values:
            sp = solar_position(times, float(lat), lon, 0.0, altitude=0.0)
            az = 180.0 if lat >= 0 else 0.0
            for tl in tls:
                components = clear_components(sp, 0.0, tl, extra)
                # Each row is one orientation. Keep the original scan order for ties.
                angles = np.asarray(tilt_values, dtype=float)[:, None]
                curves = poa_from_components(*components, sp, angles, az, doy)
                for tilt, cs in zip(tilt_values, curves):
                    k = float(cs @ obs / max(cs @ cs, 1e-9))
                    rows.append((float(lat), float(tilt), az, tl, k, float(np.sqrt(np.mean((obs - k * cs) ** 2)))))
        return pd.DataFrame(rows, columns=["lat", "tilt", "azimuth", "tl", "scale", "rmse"])

    tls = CFG.ENVELOPE_LINKE_GRID
    grid = scan(lats, tilts, lon_clock, tls)
    b = grid.loc[grid["rmse"].idxmin()]
    # refine the clock longitude at the coarse optimum (solar-noon centroid is biased by asymmetric clear days)
    lon_rows = []
    for dl in (np.arange(-3.0, 3.01, 0.5) if fixed_lon is None else [0.0]):
        g1 = scan([b["lat"]], [b["tilt"]], lon_clock + dl, [b["tl"]])
        lon_rows.append((lon_clock + dl, float(g1["rmse"].iloc[0])))
    lon_clock = float(min(lon_rows, key=lambda r: r[1])[0])
    grid = scan(lats, tilts, lon_clock, [b["tl"]])
    b = grid.loc[grid["rmse"].idxmin()]
    region = grid[grid["rmse"] <= b["rmse"] * (1 + CFG.ENVELOPE_TOL)]
    lat_w = float(region["lat"].max() - region["lat"].min())
    flat = grid[grid["tilt"] == 0]
    ghi_ratio = float(flat["rmse"].min() / b["rmse"]) if len(flat) else 1.0
    out = {"n_clear_days": n_days, "n_samples": len(cd), "lon_clock": lon_clock,
           "best": {"lat": float(b["lat"]), "tilt": float(b["tilt"]), "azimuth": float(b["azimuth"]),
                    "scale": float(b["scale"]), "linke_turbidity": float(b["tl"]), "rmse": float(b["rmse"]), "lon_clock": round(lon_clock, 2)},
           "region": {"lat": [float(region["lat"].min()) - CFG.ENVELOPE_LAT_GRID[2] / 2,
                              float(region["lat"].max()) + CFG.ENVELOPE_LAT_GRID[2] / 2],   # +/- half a grid step
                      "tilt": [float(region["tilt"].min()), float(region["tilt"].max())]},
           "ghi_rmse_ratio": ghi_ratio,
           "poa_evidence": bool(region["tilt"].min() > 0 and ghi_ratio > 1 + CFG.ENVELOPE_TOL)}
    if lat_w > CFG.ENVELOPE_MAX_LAT_REGION_DEG:
        return {**out, "ok": False, "why": f"latitude region {lat_w:.0f}° wide (limit "
                                           f"{CFG.ENVELOPE_MAX_LAT_REGION_DEG:g}°): too few clear days to fix it"}
    return {**out, "ok": True}


# --------------------------------------------------------------------------- daylight window
def daylight(can: pd.DataFrame, loc: Rung, minutes: Optional[float]) -> tuple[Rung, pd.Series]:
    tried = []
    t = can[TIMESTAMP]
    if loc.value:
        from src.qc import zenith
        z = zenith(t, loc.value["latitude"], loc.value["longitude"], loc.value.get("utc_offset_hours") or 0.0)
        mask = pd.Series(z < 90.0, index=can.index)
        return Rung("daylight window", "solar geometry", 1, None, None, "solar elevation > 0",
                    int(mask.sum()), tried, _window(t, mask, can)), mask
    tried.append("rung 1 (solar geometry): location not established")
    if IRRADIANCE in can and minutes:
        try:
            from pvanalytics.features.daytime import power_or_irradiance
            s = pd.Series(can[IRRADIANCE].clip(lower=0).to_numpy(float), index=pd.DatetimeIndex(t))
            s = s[~s.index.duplicated()]
            d = power_or_irradiance(s, freq=f"{int(minutes)}min")
            mask = pd.Series(d.reindex(pd.DatetimeIndex(t)).fillna(False).to_numpy(bool), index=can.index)
            if mask.any():
                return Rung("daylight window", "this dataset's irradiance distribution", 2, None, None,
                            "pvanalytics daytime.power_or_irradiance", int(mask.sum()), tried,
                            _window(t, mask, can)), mask
            tried.append("rung 2 (irradiance distribution): pvanalytics found no daytime")
        except Exception as exc:  # noqa: BLE001
            tried.append(f"rung 2 (irradiance distribution): {type(exc).__name__}: {exc}")
    else:
        tried.append("rung 2 (irradiance distribution): no irradiance or no regular interval")
    mask = (pd.to_numeric(can[POWER], errors="coerce") > 0) if POWER in can else pd.Series(False, index=can.index)
    return Rung("daylight window", "hours with non-zero power", 3, None, None, "power > 0", int(mask.sum()), tried,
                _window(t, mask, can)), mask


def _window(t: pd.Series, mask: pd.Series, can: pd.DataFrame) -> dict:
    """Clock hours of daylight, and the midday hours (used by the temperature-inversion rule), from THIS data."""
    h = pd.to_datetime(t).dt.hour
    day_hours = sorted(set(h[mask.to_numpy()].tolist()))
    if not day_hours:
        return {"daylight_hours": [], "midday_hours": [], "after_sunrise_hours": []}
    if IRRADIANCE in can:
        med = can.loc[mask.to_numpy()].groupby(h[mask.to_numpy()])[IRRADIANCE].median()
        midday = sorted(int(x) for x in med.index[med >= CFG.MIDDAY_FRACTION * med.max()])
    else:
        midday = day_hours[len(day_hours) // 4: len(day_hours) - len(day_hours) // 4]
    return {"daylight_hours": [int(x) for x in day_hours], "midday_hours": midday,
            "after_sunrise_hours": [int(x) for x in day_hours[:CFG.INVERSION_AFTER_SUNRISE_HOURS]],
            "night_rows": int((~mask).sum())}


# --------------------------------------------------------------------------- cloud-enhancement tolerance
def enhancement_tolerance(can: pd.DataFrame, loc: Rung, kind: str) -> tuple[Rung, Optional[np.ndarray]]:
    if kind != "poa" or not loc.value or loc.value.get("tilt") is None:
        why = "irradiance is not POA" if kind != "poa" else "tilt and location not established"
        return Rung("cloud-enhancement tolerance", f"none: {why}", 2, None, None, "", 0, [why]), None
    from src.solar import clearsky
    v = loc.value
    cs = clearsky(can[TIMESTAMP], v["latitude"], v["longitude"], tilt=v["tilt"],
                  azimuth=v["azimuth"] if v.get("azimuth") is not None else (180.0 if v["latitude"] >= 0 else 0.0),
                  utc_offset_hours=v.get("utc_offset_hours") or 0.0, linke_turbidity=CFG.LINKE_TURBIDITY,
                  altitude=0.0)["clearsky_poa"].to_numpy()
    g = can[IRRADIANCE].to_numpy(float)
    ok = (cs >= CFG.ENHANCEMENT_MIN_CLEARSKY_W) & np.isfinite(g)
    if ok.sum() < CFG.STC_FIT_MIN_ROWS:
        return Rung("cloud-enhancement tolerance", "none: too few rows under a high clear sky", 2, None, None, "",
                    int(ok.sum())), cs
    k = g[ok] / cs[ok]
    return Rung("cloud-enhancement tolerance", "fitted to this dataset", 1, float(np.quantile(k, CFG.ENHANCEMENT_QUANTILE)),
                None, f"{CFG.ENHANCEMENT_QUANTILE:.1%} quantile of G / clear-sky POA where clear-sky POA >= "
                      f"{CFG.ENHANCEMENT_MIN_CLEARSKY_W:g} W/m²", int(ok.sum())), cs
