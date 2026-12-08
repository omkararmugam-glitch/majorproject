"""More physics, beside (never inside) the pipeline: clear-sky detection, a single-diode model fitted from the record's
own I-V operating points, and an incidence-angle modifier. Every number is computed from ONE site's own record and
geometry; nothing here changes cleaning, features, training, the PVWatts chain or any interval.

1. Clear-sky detection (Reno & Hansen 2016; extended to plane-of-array irradiance and with thresholds interpolated by
   sample interval from Jordan & Hansen 2023, Table 1): ``pvlib.clearsky.detect_clearsky(..., infer_limits=True)`` on the
   site's measured irradiance against its own Ineichen clear-sky plane-of-array irradiance (src.solar.clearsky), over
   a regular grid of the record's own sampling interval. A per-timestamp clear / not-clear flag replaces a threshold
   we chose. Used for the Regime column (Forecast), for selecting the single-diode fit rows, and for stratifying
   interval coverage.

2. Single-diode model (De Soto et al. 2006). The record carries the device's operating point at every timestamp (Isc,
   Voc, Imp, Vmp; the pipeline keeps them for audit and never uses them as features: they are measured in the same I-V
   sweep as Pmax). Steps:
     a. fit rows: clear (1.), irradiance >= ``SDM_MIN_IRRADIANCE``, trainable, on DEVELOPMENT days only (the whole-day
        hold-out is never seen, so the comparison is fair);
     b. characteristic values extrapolated to STC (1000 W/m², 25 °C) by least squares on those rows, with their
        temperature coefficients fitted alongside (alpha_sc for Isc, beta_voc for Voc):
          Isc·1000/G = Isc0 + alpha_sc·(T - 25)              Imp·1000/G = Imp0 + alpha_imp·(T - 25)
          Voc = Voc0 + beta_voc·(T - 25) + c·ln(G/1000)      Vmp = Vmp0 + beta_vmp·(T - 25) + d·ln(G/1000)
        T is the measured module (back-of-module) temperature, used as the cell temperature;
     c. the five De Soto parameters by ``pvlib.ivtools.sdm.fit_desoto``. Cells in series are not in the file: every
        count that puts the STC open-circuit voltage per cell inside the silicon range is fitted and the one with the
        lowest development-row error is kept (all candidates are reported);
     d. prediction over the record: ``pvlib.pvsystem.calcparams_desoto`` -> ``max_power_point``.
   Uncertainty: a row bootstrap of steps b-c. A fit that does not converge, has a non-physical parameter
   (R_s or R_sh <= 0, ideality outside 0.8-2.5) or misses its own STC maximum power by more than ``SDM_PMP_TOL``
   is POORLY CONDITIONED: the site falls back to PVWatts and the record says so. A dataset without the four I-V
   columns falls through the same ladder.

3. Incidence-angle modifier: ``pvlib.iam.physical`` (Fresnel reflection and Snell refraction through glass, n = 1.526,
   K = 4 /m, L = 2 mm; the diffuse parts by ``pvlib.iam.marion_diffuse``). The measured plane-of-array total is split
   into beam / sky-diffuse / ground parts by GTI-DIRINT (``pvlib.irradiance.gti_dirint``) and the shares are applied to
   the MEASURED total, so the modifier is the only change. Reported: physics-chain error with and without it, on the
   same rows, by hour of day.

Outputs (per site, ``artifacts/sites/<site_id>/physics/``): ``clearsky.parquet`` (flags), ``physics_models.json``
(fit, comparison, IAM effect, regime comparison), ``physics_models.md``. Run:  python scripts/physics_extended.py SITE
"""
from __future__ import annotations

import json
import re
from typing import Optional

import numpy as np
import pandas as pd
import pvlib

from src.config import CFG
from src.schema import IRRADIANCE, MODULE_TEMP, POWER

SDM_MIN_IRRADIANCE = 700.0          # W/m²: high-irradiance rows only for the STC extrapolation
SDM_PMP_TOL = 0.03                  # the fitted model must reproduce its own STC Pmp within 3 %
SDM_BOOTSTRAP = 60                  # row resamples for the parameter uncertainty
VOC_PER_CELL = (0.55, 0.78)         # V: STC open-circuit voltage per silicon cell (c-Si to heterojunction)
CELL_COUNTS = (32, 36, 40, 48, 54, 60, 66, 72, 80, 90, 96, 108, 120, 128, 132, 144)
EG_REF, DEGDT = 1.121, -0.0002677   # silicon band gap (eV) and its temperature dependence (De Soto defaults)
ALPHA_SC_PHYSICAL_REL = 0.0003      # 1/°C: a physically signed Isc coefficient (heterojunction / c-Si order), sensitivity
IAM_MODEL = "physical"
IAM_PARAMS = {"n": 1.526, "K": 4.0, "L": 0.002}
SUBDIR = "physics"

IV_PATTERNS = {"isc": r"^i_?sc", "voc": r"^v_?oc", "imp": r"^i_?(mp|pmax|max)", "vmp": r"^v_?(mp|pmax|max)"}


# --------------------------------------------------------------------------- helpers
def _out_dir(site_id: str):
    from src.registry import site_dir
    d = site_dir(site_id) / SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def iv_columns(df: pd.DataFrame) -> dict[str, str]:
    """The record's own I-V operating-point columns, found by name ({} when any of the four is absent)."""
    found = {}
    for key, pat in IV_PATTERNS.items():
        hit = [c for c in df.columns if re.match(pat, re.sub(r"[^a-z0-9_]", "", c.lower()))]
        if hit:
            found[key] = hit[0]
    return found if len(found) == 4 else {}


def _geometry(site_id: str) -> Optional[dict]:
    from src.registry import site_geometry_or_none
    return site_geometry_or_none(site_id)


def _step_minutes(t: pd.Series) -> float:
    from src.ingestion.ladders import dominant_minutes
    return float(dominant_minutes(t) or 60.0)


# --------------------------------------------------------------------------- 1. clear-sky detection
def detect_clear(site_id: str, rec: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per-timestamp clear-sky flag for the site's own record: columns ``timestamp``, ``clear`` (bool, or NA where it
    cannot run), ``clearsky_poa``. Without geometry the flag is NA for every row and ``attrs['reason']`` says why."""
    from src.site_data import load_site_clean
    from src.solar import clearsky
    rec = load_site_clean(site_id) if rec is None else rec
    t = pd.to_datetime(rec[CFG.TIME_COL])
    out = pd.DataFrame({CFG.TIME_COL: t.to_numpy(), "clear": pd.array([pd.NA] * len(rec), dtype="boolean"),
                        "clearsky_poa": np.nan})
    geo = _geometry(site_id)
    if geo is None:
        out.attrs["reason"] = "the site has no latitude / longitude / tilt / azimuth / clock in its own record"
        return out
    step = _step_minutes(t)
    if not 1 <= step <= 30:
        out.attrs["reason"] = f"sampling interval {step:g} min is outside 1-30 min (Jordan & Hansen 2023, Table 1)"
        return out
    meas = pd.Series(rec[IRRADIANCE].to_numpy(float), index=pd.DatetimeIndex(t)).groupby(level=0).mean()
    grid = pd.date_range(meas.index.min().floor("D"), meas.index.max().ceil("D"), freq=f"{int(step)}min")
    cs = clearsky(grid, geo["lat"], geo["lon"], tilt=geo["tilt"], azimuth=geo["azimuth"],
                  utc_offset_hours=geo["utc_offset_hours"], altitude=geo["altitude"])["clearsky_poa"]
    m = meas.reindex(grid)
    # a missing sample (the file's own pre-filter, a gap) can never be clear: it is not filled. Rolling statistics
    # over a window holding one is NaN, and a NaN comparison is not-clear.
    flag = pvlib.clearsky.detect_clearsky(m, cs, times=grid, infer_limits=True)
    flag = flag.astype(bool) & m.notna()
    out["clear"] = pd.array(flag.reindex(pd.DatetimeIndex(t)).to_numpy(bool), dtype="boolean")
    out["clearsky_poa"] = cs.reindex(pd.DatetimeIndex(t)).to_numpy(float)
    out.attrs.update(method="pvlib.clearsky.detect_clearsky (Reno & Hansen 2016; POA and interval-dependent "
                            "thresholds: Jordan & Hansen 2023, infer_limits=True)", step_minutes=step)
    return out


def clear_flags(site_id: str, refresh: bool = False) -> pd.DataFrame:
    """``detect_clear`` cached per site in ``physics/clearsky.parquet`` (recomputed when the record is newer)."""
    from src.site_data import CLEAN_FILE
    from src.registry import site_dir
    p = site_dir(site_id) / SUBDIR / "clearsky.parquet"
    src = site_dir(site_id) / CLEAN_FILE
    if p.exists() and not refresh and (not src.exists() or p.stat().st_mtime >= src.stat().st_mtime):
        return pd.read_parquet(p)
    out = detect_clear(site_id)
    reason = out.attrs.get("reason")
    _out_dir(site_id)
    out.assign(reason=reason).to_parquet(p, index=False)
    return pd.read_parquet(p)


# --------------------------------------------------------------------------- 2. single-diode model
def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Coefficients, their standard errors, and the condition number of X."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), float(np.linalg.cond(X))


def stc_values(rows: pd.DataFrame, iv: dict) -> dict:
    """Characteristic values at STC with their temperature coefficients (and standard errors) from ``rows``."""
    g = rows[IRRADIANCE].to_numpy(float)
    dt = rows[MODULE_TEMP].to_numpy(float) - 25.0
    lng = np.log(g / 1000.0)
    one = np.ones_like(g)
    out, se, cond = {}, {}, {}
    for key, design in (("isc", np.c_[one, dt]), ("imp", np.c_[one, dt])):
        b, s, c = _ols(design, rows[iv[key]].to_numpy(float) * 1000.0 / g)
        out[f"{key}_stc"], out[f"alpha_{key}"] = b
        se[f"{key}_stc"], se[f"alpha_{key}"] = s
        cond[key] = c
    for key in ("voc", "vmp"):
        b, s, c = _ols(np.c_[one, dt, lng], rows[iv[key]].to_numpy(float))
        out[f"{key}_stc"], out[f"beta_{key}"], out[f"{key}_lng"] = b
        se[f"{key}_stc"], se[f"beta_{key}"], se[f"{key}_lng"] = s
        cond[key] = c
    out["pmp_stc"] = out["imp_stc"] * out["vmp_stc"]
    return {"values": out, "se": se, "condition_number": cond}


VTH_25 = 1.380649e-23 * (25 + 273.15) / 1.602176634e-19       # thermal voltage at 25 °C (V)
# multi-start: pvlib's default start (ideality 1.5, R_sh 100 ohm) does not converge for a high-R_sh heterojunction
# module; every start is tried and the first physical root kept (they agree when several converge)
STARTS = [(fac, rsh, meth) for fac in (1.5, 1.0, 1.2, 2.0) for rsh in (100.0, 500.0, 3000.0) for meth in ("hybr", "lm")]


def _desoto(v: dict, cells: int, alpha_sc: Optional[float] = None) -> tuple[Optional[dict], dict]:
    a_sc = float(v["alpha_isc"] if alpha_sc is None else alpha_sc)
    last, tried = "", 0
    for fac, rsh, meth in STARTS:
        tried += 1
        a0 = fac * VTH_25 * cells
        io0 = v["isc_stc"] * np.exp(-v["voc_stc"] / a0)
        rs0 = max((a0 * np.log1p((v["isc_stc"] - v["imp_stc"]) / io0) - v["vmp_stc"]) / v["imp_stc"], 0.05)
        try:
            params, res = pvlib.ivtools.sdm.fit_desoto(
                v["vmp_stc"], v["imp_stc"], v["voc_stc"], v["isc_stc"], a_sc, v["beta_voc"], cells, EgRef=EG_REF,
                dEgdT=DEGDT, init_guess={"a_0": a0, "Rsh_0": rsh, "Io_0": io0, "Rs_0": rs0},
                root_kwargs={"method": meth})
        except Exception as exc:  # noqa: BLE001  (a root-finder failure: try the next start)
            last = f"{type(exc).__name__}: {str(exc).splitlines()[-1].strip()}"
            continue
        p = {k: float(params[k]) for k in ("I_L_ref", "I_o_ref", "R_s", "R_sh_ref", "a_ref")}
        if p["R_s"] <= 0 or p["R_sh_ref"] <= 0 or p["I_o_ref"] <= 0:
            last = f"non-physical root (R_s {p['R_s']:.3g}, R_sh {p['R_sh_ref']:.3g})"
            continue
        p["ideality"] = p["a_ref"] / (cells * VTH_25)
        p["alpha_sc"] = a_sc
        return p, {"converged": True, "message": str(getattr(res, "message", "")),
                   "start": {"ideality_0": fac, "R_sh_0": rsh, "method": meth}, "starts_tried": tried}
    return None, {"converged": False, "message": f"no start of {len(STARTS)} converged to a physical root ({last})"}


def sdm_power(p: dict, g, t) -> np.ndarray:
    """Maximum power (W) of the fitted single-diode model at irradiance ``g`` (W/m²) and cell temperature ``t``."""
    g = np.clip(np.asarray(g, float), 1e-3, None)
    il, io, rs, rsh, nnsvth = pvlib.pvsystem.calcparams_desoto(
        g, np.asarray(t, float), p["alpha_sc"], p["a_ref"], p["I_L_ref"], p["I_o_ref"], p["R_sh_ref"], p["R_s"],
        EgRef=EG_REF, dEgdT=DEGDT)
    mpp = pvlib.pvsystem.max_power_point(il, io, rs, rsh, nnsvth, method="newton")
    return np.asarray(mpp["p_mp"], float)


def _condition(p: Optional[dict], status: dict, v: dict) -> tuple[bool, list[str]]:
    why = []
    if p is None or not status.get("converged"):
        why.append("fit_desoto did not converge: " + status.get("message", ""))
        return False, why
    if p["R_s"] <= 0 or p["R_sh_ref"] <= 0 or p["I_o_ref"] <= 0:
        why.append(f"non-physical parameter (R_s {p['R_s']:.3g}, R_sh {p['R_sh_ref']:.3g}, I_o {p['I_o_ref']:.3g})")
    if not 0.8 <= p["ideality"] <= 2.5:
        why.append(f"diode ideality {p['ideality']:.2f} outside 0.8-2.5")
    pm = float(sdm_power(p, [1000.0], [25.0])[0])
    if abs(pm / v["pmp_stc"] - 1) > SDM_PMP_TOL:
        why.append(f"reproduces STC Pmp {pm:.1f} W against {v['pmp_stc']:.1f} W extrapolated (> {SDM_PMP_TOL:.0%})")
    return not why, why


def fit_single_diode(site_id: str, rec: pd.DataFrame, clear: pd.Series, dev_mask: np.ndarray,
                     seed: int = CFG.RANDOM_SEED, clear_reason: Optional[str] = None) -> dict:
    """The single-diode fit for one site, or the fallback with its reason. See the module docstring."""
    iv = iv_columns(rec)
    if not iv:
        return {"in_force": "pvwatts", "reason": "no I-V operating-point columns (Isc, Voc, Imp, Vmp) in the record"}
    if clear.isna().all():
        return {"in_force": "pvwatts", "iv_columns": iv, "reason": "clear-sky detection could not run ("
                + (clear_reason or "reason not recorded") + "), so there are no clear rows to fit on"}
    ok = (rec["is_trainable"].to_numpy(bool) & dev_mask & clear.fillna(False).to_numpy(bool)
          & (rec[IRRADIANCE].to_numpy(float) >= SDM_MIN_IRRADIANCE) & rec[MODULE_TEMP].notna().to_numpy())
    for c in iv.values():
        ok &= rec[c].notna().to_numpy() & (rec[c].to_numpy(float) > 0)
    rows = rec.loc[ok]
    if len(rows) < 30:
        return {"in_force": "pvwatts", "reason": f"only {len(rows)} clear development rows at >= "
                                                 f"{SDM_MIN_IRRADIANCE:g} W/m² with all four I-V values (needs 30)"}
    stc = stc_values(rows, iv)
    v = stc["values"]
    dev_rows = rec.loc[rec["is_trainable"].to_numpy(bool) & dev_mask & rec[MODULE_TEMP].notna().to_numpy()]
    cands = []
    for n in CELL_COUNTS:
        per = v["voc_stc"] / n
        if not VOC_PER_CELL[0] <= per <= VOC_PER_CELL[1]:
            continue
        p, status = _desoto(v, n)
        good, why = _condition(p, status, v)
        mae = (float(np.nanmean(np.abs(sdm_power(p, dev_rows[IRRADIANCE], dev_rows[MODULE_TEMP])
                                       - dev_rows[POWER].to_numpy(float)))) if p is not None else None)
        cands.append({"cells_in_series": n, "voc_per_cell": round(per, 4), "params": p, "status": status,
                      "well_conditioned": good, "problems": why, "dev_mae_w": mae})
    usable = [c for c in cands if c["well_conditioned"]]
    base = {"iv_columns": iv, "fit_rows": int(len(rows)), "fit_days": int(rows[CFG.TIME_COL].dt.normalize().nunique()),
            "fit_irradiance_range": [float(rows[IRRADIANCE].min()), float(rows[IRRADIANCE].max())],
            "fit_temperature_range": [float(rows[MODULE_TEMP].min()), float(rows[MODULE_TEMP].max())],
            "stc": stc, "candidates": cands}
    if not usable:
        return {**base, "in_force": "pvwatts",
                "reason": "single-diode fit poorly conditioned for every cell count: "
                          + "; ".join(f"{c['cells_in_series']} cells: {', '.join(c['problems'])}" for c in cands)}
    best = min(usable, key=lambda c: c["dev_mae_w"])
    # uncertainty: refit steps b-c on row resamples at the chosen cell count
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(SDM_BOOTSTRAP):
        r = rows.iloc[rng.integers(0, len(rows), len(rows))]
        vb = stc_values(r, iv)["values"]
        pb, sb = _desoto(vb, best["cells_in_series"])
        if pb is not None and sb["converged"]:
            boot.append(pb)
    keys = ("I_L_ref", "I_o_ref", "R_s", "R_sh_ref", "a_ref", "ideality")
    unc = {k: {"sd": float(np.std([b[k] for b in boot], ddof=1)) if len(boot) > 1 else None,
               "p2_5": float(np.percentile([b[k] for b in boot], 2.5)) if boot else None,
               "p97_5": float(np.percentile([b[k] for b in boot], 97.5)) if boot else None} for k in keys}
    warnings = []
    if v["alpha_isc"] <= 0:
        warnings.append(f"fitted alpha_sc {v['alpha_isc']:+.5f} A/°C ({100 * v['alpha_isc'] / v['isc_stc']:+.3f} %/°C) "
                        "has the non-physical sign: on this record Isc/G falls as module temperature rises, so the "
                        "coefficient absorbs whatever co-varies with temperature (season, angle of incidence, spectrum, "
                        "soiling). It is used as fitted (an empirical coefficient); the sensitivity row uses "
                        f"+{100 * ALPHA_SC_PHYSICAL_REL:.2f} %/°C instead")
    same = sorted({c["cells_in_series"] for c in usable})
    if len(same) > 1:
        warnings.append(f"cell count not identified by the fit: {same} all give the same parameters (a_ref is fitted; "
                        "the count only changes the implied ideality), so the choice does not change any prediction")
    phys_alpha = ALPHA_SC_PHYSICAL_REL * v["isc_stc"]
    p_phys, s_phys = _desoto(v, best["cells_in_series"], alpha_sc=phys_alpha)
    return {**base, "in_force": "single_diode", "cells_in_series": best["cells_in_series"], "warnings": warnings,
            "params_physical_alpha": p_phys if s_phys.get("converged") else None,
            "cells_in_series_source": "inferred: the count with the lowest development-row error among those putting "
                                      f"STC Voc per cell in {VOC_PER_CELL[0]}-{VOC_PER_CELL[1]} V (not in the file)",
            "params": best["params"], "uncertainty": unc, "bootstrap_converged": len(boot),
            "bootstrap_requested": SDM_BOOTSTRAP}


# --------------------------------------------------------------------------- 3. incidence-angle modifier
def iam_factor(site_id: str, rec: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Per row: angle of incidence, beam share of the measured POA (GTI-DIRINT), and the effective / measured ratio
    under ``pvlib.iam.physical``. None without geometry."""
    from src.solar import solar_position, to_aware
    geo = _geometry(site_id)
    if geo is None:
        return None
    t = pd.DatetimeIndex(pd.to_datetime(rec[CFG.TIME_COL]))
    sp = solar_position(t, geo["lat"], geo["lon"], geo["utc_offset_hours"], geo["altitude"])
    aoi = pvlib.irradiance.aoi(geo["tilt"], geo["azimuth"], sp["zenith"].to_numpy(), sp["azimuth"].to_numpy())
    poa = rec[IRRADIANCE].to_numpy(float)
    aware = to_aware(t, geo["utc_offset_hours"])
    pres = pvlib.atmosphere.alt2pres(geo["altitude"])
    comp = pvlib.irradiance.gti_dirint(pd.Series(poa, index=aware), pd.Series(aoi, index=aware),
                                       pd.Series(sp["zenith"].to_numpy(), index=aware),
                                       pd.Series(sp["azimuth"].to_numpy(), index=aware), aware, geo["tilt"],
                                       geo["azimuth"], pressure=pres, use_delta_kt_prime=False)
    tot = pvlib.irradiance.get_total_irradiance(geo["tilt"], geo["azimuth"], sp["zenith"].to_numpy(),
                                                sp["azimuth"].to_numpy(), comp["dni"].fillna(0).to_numpy(),
                                                comp["ghi"].fillna(0).to_numpy(), comp["dhi"].fillna(0).to_numpy(),
                                                albedo=0.2, model="isotropic")
    gl = np.asarray(tot["poa_global"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        beam = np.where(gl > 0, np.asarray(tot["poa_direct"], float) / gl, 0.0)
        sky = np.where(gl > 0, np.asarray(tot["poa_sky_diffuse"], float) / gl, 1.0)
    beam, sky = np.clip(np.nan_to_num(beam), 0, 1), np.clip(np.nan_to_num(sky), 0, 1)
    ground = np.clip(1 - beam - sky, 0, 1)
    d = pvlib.iam.marion_diffuse(IAM_MODEL, geo["tilt"], **IAM_PARAMS)
    k_beam = np.nan_to_num(pvlib.iam.physical(aoi, **IAM_PARAMS), nan=0.0)
    ratio = beam * k_beam + sky * float(d["sky"]) + ground * float(d["ground"])
    return pd.DataFrame({"aoi": np.asarray(aoi, float), "beam_share": beam, "iam_beam": k_beam, "iam_ratio": ratio},
                        index=rec.index)


# --------------------------------------------------------------------------- the comparison
def _metrics(pred, actual) -> dict:
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    ok = np.isfinite(pred) & np.isfinite(actual)
    e = pred[ok] - actual[ok]
    if not ok.any():
        return {"mae": None, "rmse": None, "nrmse_pct": None, "n": 0}
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "nrmse_pct": float(100 * np.sqrt(np.mean(e ** 2)) / np.mean(actual[ok])), "n": int(ok.sum())}


def _capacity_fit(power, eff, t, gamma) -> float:
    """PVWatts capacity on development rows: median of P / (G_eff/1000 · (1 + gamma (T - 25)))."""
    den = eff / 1000.0 * (1 + gamma * (t - 25.0))
    ok = np.isfinite(power) & np.isfinite(den) & (den > 0.05)
    return float(np.median(power[ok] / den[ok]))


def run(site_id: str, write: bool = True) -> dict:
    """Clear-sky flags, the single-diode fit, the IAM effect and the model comparison on identical hold-out rows."""
    from src.ingestion.train import physics_chain
    from src.models import load_model
    from src.features import conditional_features
    from src.predict import power_bounds
    from src.registry import has_model, site_metadata
    from src.site_data import load_site_clean
    from src.splits import holdout_days
    rec = load_site_clean(site_id).reset_index(drop=True)
    meta = site_metadata(site_id)
    cf = clear_flags(site_id, refresh=True) if write else detect_clear(site_id, rec)
    clear = pd.Series(cf["clear"].to_numpy(), index=rec.index, dtype="boolean")
    _, test_idx = holdout_days(rec)
    test_days = set(rec.loc[test_idx, CFG.TIME_COL].dt.normalize())
    is_test = rec[CFG.TIME_COL].dt.normalize().isin(test_days).to_numpy()
    reason = cf["reason"].iloc[0] if "reason" in cf and len(cf) else cf.attrs.get("reason")
    sdm = fit_single_diode(site_id, rec, clear, ~is_test, clear_reason=reason if isinstance(reason, str) else None)

    # the identical comparison rows: trainable hold-out rows with a measured module temperature
    rows_mask = rec["is_trainable"].to_numpy(bool) & is_test & rec[POWER].notna().to_numpy() & \
        rec[MODULE_TEMP].notna().to_numpy()
    T = rec.loc[rows_mask].copy()
    y = T[POWER].to_numpy(float)
    table = []
    from src.registry import site_geometry_or_none
    for name in ("conditional_env_time", "conditional_env"):
        if has_model(name, site_id):
            model, m = load_model(name, site_id)
            X = conditional_features(T, m["feature_set"], features=m["features"], site=site_geometry_or_none(site_id))
            lo, hi = power_bounds(m)
            table.append({"model": f"trained: {name} ({m.get('model_name')})", "kind": "trained",
                          **_metrics(np.clip(model.predict(X), lo, hi), y)})
    pv_path = None
    from src.registry import site_dir
    if (site_dir(site_id) / "pvwatts_physics.json").exists():
        pv_path = json.loads((site_dir(site_id) / "pvwatts_physics.json").read_text(encoding="utf-8"))
    cap = (pv_path or {}).get("rated_capacity_w") or meta.get("rated_capacity_w")
    gam = (pv_path or {}).get("temp_coefficient") if pv_path else meta.get("temp_coefficient")
    gam = CFG.PHYSICS_TEMP_COEFF if gam is None else gam
    if sdm.get("in_force") == "single_diode":
        table.append({"model": "single-diode (De Soto, fitted from the I-V columns; alpha_sc as fitted)",
                      "kind": "physics", **_metrics(sdm_power(sdm["params"], T[IRRADIANCE], T[MODULE_TEMP]), y)})
        if sdm.get("params_physical_alpha"):
            table.append({"model": f"single-diode, sensitivity: alpha_sc +{100 * ALPHA_SC_PHYSICAL_REL:.2f} %/°C",
                          "kind": "physics (sensitivity)",
                          **_metrics(sdm_power(sdm["params_physical_alpha"], T[IRRADIANCE], T[MODULE_TEMP]), y)})
    from src.physics_model import pvwatts_power
    from src.schema import AMBIENT_TEMP, WIND_SPEED

    def site_chain(rows: pd.DataFrame, g_in, c: float) -> np.ndarray:
        """The site's own PVWatts chain (src.physics_model.pvwatts_power: Faiman cell temperature from the MEASURED
        POA, air temperature and wind), with the power computed from ``g_in`` (the IAM-effective irradiance or not)."""
        _, t_cell = pvwatts_power(rows[IRRADIANCE], rows[AMBIENT_TEMP], rows[WIND_SPEED].fillna(0.0), c, gam)
        return np.asarray(pvlib.pvsystem.pvwatts_dc(np.clip(np.asarray(g_in, float), 0, None), t_cell, c, gam), float)
    has_weather = AMBIENT_TEMP in rec and WIND_SPEED in rec
    if cap and has_weather:
        table.append({"model": f"PVWatts (capacity {cap:g} W, gamma {100 * gam:.2f} %/°C, Faiman: the site's chain)",
                      "kind": "physics", **_metrics(site_chain(T, T[IRRADIANCE], cap), y)})
        # the single-diode model reads the MEASURED module temperature; so does this row, separating the electrical
        # model from the temperature input
        table.append({"model": "PVWatts, same chain with the measured module temperature (as the single-diode row)",
                      "kind": "physics (diagnostic)", **_metrics(physics_chain(T, cap, gam), y)})
    elif cap:
        table.append({"model": f"PVWatts (capacity {cap:g} W, gamma {100 * gam:.2f} %/°C, measured module temp)",
                      "kind": "physics", **_metrics(physics_chain(T, cap, gam), y)})

    # IAM: with and without, the capacity as in the chain AND refitted on development rows for each input
    iam = None
    fac = iam_factor(site_id, rec)
    if fac is not None and cap and has_weather:
        dev = rec["is_trainable"].to_numpy(bool) & ~is_test & rec[POWER].notna().to_numpy() & \
            rec[MODULE_TEMP].notna().to_numpy()
        g, p = rec[IRRADIANCE].to_numpy(float), rec[POWER].to_numpy(float)
        _, t = pvwatts_power(rec[IRRADIANCE], rec[AMBIENT_TEMP], rec[WIND_SPEED].fillna(0.0), cap, gam)
        t = np.asarray(t, float)
        eff = g * fac["iam_ratio"].to_numpy()
        cap_raw, cap_iam = _capacity_fit(p[dev], g[dev], t[dev], gam), _capacity_fit(p[dev], eff[dev], t[dev], gam)

        def chain(gin, c):
            return np.asarray(pvlib.pvsystem.pvwatts_dc(np.clip(gin, 0, None), t, c, gam), float)
        hrs = rec[CFG.TIME_COL].dt.hour.to_numpy()
        res = {}
        for label, gin, c in (("without IAM, capacity as in the chain", g, cap), ("with IAM, capacity as in the chain",
                                                                                  eff, cap),
                              ("without IAM, capacity refitted on development rows", g, cap_raw),
                              ("with IAM, capacity refitted on development rows", eff, cap_iam)):
            pred = chain(gin, c)
            res[label] = {"capacity_w": float(c), **_metrics(pred[rows_mask], p[rows_mask]),
                          "by_hour": {int(h): _metrics(pred[rows_mask & (hrs == h)], p[rows_mask & (hrs == h)])["mae"]
                                      for h in sorted(set(hrs[rows_mask]))}}
        aoi = fac["aoi"].to_numpy()
        iam = {"model": f"pvlib.iam.{IAM_MODEL}", "params": IAM_PARAMS,
               "diffuse": "pvlib.iam.marion_diffuse (sky, ground)", "decomposition": "pvlib.irradiance.gti_dirint",
               "aoi_on_rows": {"median": float(np.median(aoi[rows_mask])), "p95": float(np.percentile(aoi[rows_mask], 95))},
               "mean_ratio_on_rows": float(fac["iam_ratio"].to_numpy()[rows_mask].mean()),
               "results": res}

    # clear-sky regime against the earlier day labels, and the interval coverage stratified by it
    regime = _regime_comparison(site_id, rec, clear)
    out = {"site_id": site_id, "comparison_rows": int(rows_mask.sum()),
           "comparison_rows_definition": "trainable rows of the whole-day hold-out with measured module temperature "
                                         "(src.splits.holdout_days, the same split every model was scored on)",
           "clear_sky": {"method": cf.attrs.get("method") or "pvlib.clearsky.detect_clearsky (infer_limits)",
                         "available": bool(clear.notna().any()),
                         "reason": None if clear.notna().any() else (cf["reason"].iloc[0] if "reason" in cf else None),
                         "clear_share": float(clear.fillna(False).mean()) if clear.notna().any() else None},
           "single_diode": sdm, "comparison": table, "iam": iam, "regime": regime,
           "forecast_baselines": _forecast_baselines(site_id),
           "not_added": "no new ML family: the pre-registered families stand (README, Phase 4 pre-registration)"}
    if write:
        d = _out_dir(site_id)
        (d / "physics_models.json").write_text(json.dumps(out, indent=2, default=_json), encoding="utf-8")
        (d / "physics_models.md").write_text(report_md(out), encoding="utf-8")
    return out


def _json(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _regime_comparison(site_id: str, rec: pd.DataFrame, clear: pd.Series) -> dict:
    """Day labels by the earlier rule (this site's tertiles of the day clear-sky index, as the Sites dashboard labels days) against
    the share of the day's samples detect_clearsky calls clear; and interval coverage on hold-out rows by flag."""
    if clear.isna().all():
        return {"available": False}
    from src import expectation as E
    rep = E.replay(site_id)
    flags = pd.Series(clear.to_numpy(), index=pd.DatetimeIndex(rec[CFG.TIME_COL])).groupby(level=0).first()
    rep = rep.assign(clear=flags.reindex(pd.DatetimeIndex(rep["local"])).to_numpy())
    rep["day"] = rep["local"].dt.normalize()
    out: dict = {"available": True}
    if rep["low_w"].notna().any():
        ho = rep[rep["holdout"]]
        inside = (ho["actual_w"] >= ho["low_w"]) & (ho["actual_w"] <= ho["high_w"])
        out["holdout_coverage"] = {
            "clear": {"coverage": float(inside[ho["clear"] == True].mean()), "n": int((ho["clear"] == True).sum())},  # noqa: E712
            "not clear": {"coverage": float(inside[ho["clear"] == False].mean()),  # noqa: E712
                          "n": int((ho["clear"] == False).sum())},  # noqa: E712
            "nominal": 1 - CFG.CONFORMAL_ALPHA}
    # the earlier day rule (the Sites dashboard's day labels): tertiles of THIS site's day clear-sky index
    geo = _geometry(site_id)
    if geo is None:
        return out
    from src.solar import clearsky
    cs = clearsky(rep["local"], geo["lat"], geo["lon"], tilt=geo["tilt"], azimuth=geo["azimuth"],
                  utc_offset_hours=geo["utc_offset_hours"], altitude=geo["altitude"])["clearsky_poa"].to_numpy()
    d = rep.assign(cs=cs).groupby("day").agg(irr=("irradiance", "sum"), cs=("cs", "sum"),
                                              clear_share=("clear", lambda s: float(pd.Series(s).fillna(False).mean())))
    kc = d["irr"] / d["cs"].replace(0, np.nan)
    lo, hi = np.nanquantile(kc, [1 / 3, 2 / 3])
    d["earlier"] = np.where(kc <= lo, "overcast", np.where(kc <= hi, "broken", "clear"))
    d["detected"] = np.where(d["clear_share"] >= 0.5, "clear", np.where(d["clear_share"] >= 0.1, "broken",
                                                                          "overcast"))
    ct = pd.crosstab(d["earlier"], d["detected"])
    out["days"] = int(len(d))
    out["agreement"] = float((d["earlier"] == d["detected"]).mean())
    out["crosstab"] = {r: {c: int(ct.loc[r, c]) for c in ct.columns} for r in ct.index}
    out["clear_share_by_earlier_label"] = {k: float(v) for k, v in d.groupby("earlier")["clear_share"].median().items()}
    out["detected_rule"] = "a day is 'clear' when >= 50 % of its samples are detected clear, 'broken' at 10-50 %"
    return out


def _forecast_baselines(site_id: str) -> list:
    from src.registry import results_dir
    out = []
    for p in sorted(results_dir(site_id).glob("forecast_h*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        for run_ in r.get("runs", []):
            res = run_.get("result") or {}
            out.append({"task": p.stem, "model": run_.get("name"), "test_mae": res.get("mae") if isinstance(res, dict)
                        else None, "selected": run_.get("name") == r.get("selected_model")})
    return out


# --------------------------------------------------------------------------- report
def report_md(o: dict) -> str:
    L = [f"# Physics models: {o['site_id']}", "",
         f"Generated by `python scripts/physics_extended.py {o['site_id']}` (src/physics_extended.py). Comparison rows: "
         f"{o['comparison_rows']:,} ({o['comparison_rows_definition']}).", "", "## Model comparison (same rows, same metric)",
         "", "| model | MAE (W) | RMSE (W) | nRMSE (%) | n |", "|---|---:|---:|---:|---:|"]
    for r in o["comparison"]:
        L.append(f"| {r['model']} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['nrmse_pct']:.1f} | {r['n']:,} |")
    s = o["single_diode"]
    L += ["", "## Single-diode fit", "", f"In force: **{s['in_force']}**" + (f" ({s['reason']})" if s.get("reason") else "")]
    L += [f"- Warning: {w}" for w in s.get("warnings") or []]
    if s.get("params"):
        L += [f"Fit rows: {s['fit_rows']:,} clear development rows on {s['fit_days']} days, irradiance "
              f"{s['fit_irradiance_range'][0]:.0f}-{s['fit_irradiance_range'][1]:.0f} W/m², module temperature "
              f"{s['fit_temperature_range'][0]:.1f}-{s['fit_temperature_range'][1]:.1f} °C. Cells in series: "
              f"{s['cells_in_series']} ({s['cells_in_series_source']}).", "",
              "| parameter | value | bootstrap sd | 95 % range |", "|---|---:|---:|---|"]
        for k in ("I_L_ref", "I_o_ref", "R_s", "R_sh_ref", "a_ref", "ideality"):
            u = s["uncertainty"][k]
            L.append(f"| {k} | {s['params'][k]:.4g} | {u['sd']:.3g} | {u['p2_5']:.4g} – {u['p97_5']:.4g} |")
        v, se = s["stc"]["values"], s["stc"]["se"]
        L += ["", "STC values (least squares on the fit rows):", "",
              "| quantity | value | se |", "|---|---:|---:|"]
        for k in ("isc_stc", "voc_stc", "imp_stc", "vmp_stc", "alpha_isc", "beta_voc"):
            L.append(f"| {k} | {v[k]:.4g} | {se[k]:.2g} |")
        L.append(f"| pmp_stc | {v['pmp_stc']:.2f} | |")
    if s.get("candidates"):
        L += ["", "Cell-count candidates:", "", "| cells | Voc/cell (V) | well conditioned | dev MAE (W) | problems |",
              "|---:|---:|---|---:|---|"]
        for c in s["candidates"]:
            L.append(f"| {c['cells_in_series']} | {c['voc_per_cell']} | {c['well_conditioned']} | "
                     f"{'' if c['dev_mae_w'] is None else f'{c['dev_mae_w']:.2f}'} | {'; '.join(c['problems'])} |")
    if o.get("iam"):
        i = o["iam"]
        L += ["", f"## Incidence-angle modifier: `{i['model']}` {i['params']}", "",
              f"Beam / diffuse split of the measured POA by {i['decomposition']}; diffuse by {i['diffuse']}. Median AOI "
              f"on the comparison rows {i['aoi_on_rows']['median']:.1f}°, 95th percentile {i['aoi_on_rows']['p95']:.1f}°; "
              f"mean effective / measured {i['mean_ratio_on_rows']:.4f}.", "",
              "| physics chain | capacity (W) | MAE (W) | RMSE (W) |", "|---|---:|---:|---:|"]
        for k, r in i["results"].items():
            L.append(f"| {k} | {r['capacity_w']:.1f} | {r['mae']:.3f} | {r['rmse']:.3f} |")
        keys = list(i["results"])
        hrs = sorted(i["results"][keys[0]]["by_hour"])
        L += ["", "MAE by hour of day (W), capacity refitted:", "", "| hour | without IAM | with IAM |", "|---:|---:|---:|"]
        for h in hrs:
            a, b = i["results"][keys[2]]["by_hour"].get(h), i["results"][keys[3]]["by_hour"].get(h)
            if a is not None and b is not None:
                L.append(f"| {h:02d} | {a:.2f} | {b:.2f} |")
    r = o["regime"]
    L += ["", "## Clear-sky detection", "", f"{o['clear_sky']['method']}. Share of samples detected clear: "
          + (f"{o['clear_sky']['clear_share']:.1%}" if o["clear_sky"]["clear_share"] is not None else "n/a")]
    if r.get("crosstab"):
        cols = sorted({c for v in r["crosstab"].values() for c in v})
        L += ["", f"Day labels, earlier rule (rows) against detection (columns; {r['detected_rule']}); agreement "
              f"{r['agreement']:.1%} of {r['days']} days:", "", "| earlier \\ detected | " + " | ".join(cols) + " |",
              "|---|" + "---:|" * len(cols)]
        for k, v in r["crosstab"].items():
            L.append(f"| {k} | " + " | ".join(str(v.get(c, 0)) for c in cols) + " |")
    if r.get("holdout_coverage"):
        h = r["holdout_coverage"]
        L += ["", f"Hold-out coverage of the 90 % interval: clear {h['clear']['coverage']:.3f} (n {h['clear']['n']:,}), "
              f"not clear {h['not clear']['coverage']:.3f} (n {h['not clear']['n']:,}); nominal {h['nominal']:.2f}."]
    L += ["", "## Not added", "", "No fourth ML family: the pre-registered families stand. Features move accuracy; "
          "architecture does not. Physics-informed hybrids (feature augmentation, residual learning) were tested in "
          "published work with negligible test gain and no data-efficiency benefit; that negative result is cited "
          "(docs/related_work.md; the reference is a placeholder for the author to fill), not reproduced."]
    return "\n".join(L) + "\n"
