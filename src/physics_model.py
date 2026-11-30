"""PVWatts physics model: output from site specifications alone, no training data.

Model chain (every step reuses the pvlib wrappers in ``src.solar``)::

    GHI (or POA Gt), Tamb, WS, time
      -> solar position             src.solar.solar_position      (pvlib.solarposition, NREL)
      -> plane-of-array irradiance  src.solar.transpose_ghi       (Erbs split + pvlib.irradiance.get_total_irradiance)
      -> cell temperature           src.solar.module_temperature  (Faiman, CFG.MODULE_TEMP_MODEL)
      -> DC power                   pvlib.pvsystem.pvwatts_dc     (rated capacity, temperature coefficient)

With ``irradiance_is_poa=True`` the transposition is skipped (the input already is plane-of-array).

Domain rule identical to the trained models: plane-of-array irradiance below the lowest irradiance
the physics model was VALIDATED on (derived from the 2010 validation rows, 100.0113 W/m²; stored as
``validity_domain`` in the sidecar) -> ``in_domain=False``, ``GT_BELOW_DOMAIN``,
``predicted_pmax=None``; physically impossible inputs -> ``PHYSICALLY_INCONSISTENT``.

``expected_mae`` and the interval come from the validation on the 2010 record (:func:`validate`),
stored per irradiance band in ``artifacts/models/<default site>/pvwatts_physics.json``. They are
scaled by ``rated_capacity_w / validated capacity`` and flagged ``expected_mae_extrapolated=True``
whenever the request is not the validated site (the error was measured at one site only).
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
import pvlib

from src.config import CFG
from src.contracts import (HARD_OOD_REASONS, FeatureVector, OODReason, PredictionMode, PredictionResult,
                           WeatherSource)
from src.evaluate import gt_regime_label
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, WIND_SPEED
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

PHYSICS_MODEL_NAME = "pvwatts_physics"


# --------------------------------------------------------------------------- vectorised core
def poa_from_ghi(ghi, local_times, latitude: float, longitude: float, tilt: float, azimuth: float,
                 utc_offset_hours: Optional[float] = None, altitude: float = 0.0) -> np.ndarray:
    """GHI -> plane-of-array irradiance (src.solar.transpose_ghi: Erbs split + isotropic transposition)."""
    from src.solar import transpose_ghi
    return transpose_ghi(local_times, ghi, latitude, longitude, tilt=tilt, azimuth=azimuth,
                         utc_offset_hours=utc_offset_hours, altitude=altitude)


def pvwatts_power(poa, tamb, ws, rated_capacity_w: float,
                  temp_coefficient: float = CFG.PHYSICS_TEMP_COEFF) -> tuple[np.ndarray, np.ndarray]:
    """PVWatts DC power (W) and Faiman cell temperature (°C) from POA irradiance, air temperature, wind."""
    from src.solar import module_temperature
    poa = np.clip(np.asarray(poa, float), 0, None)
    t_cell = module_temperature(poa, tamb, ws)                     # Faiman (CFG.MODULE_TEMP_MODEL)
    pdc = pvlib.pvsystem.pvwatts_dc(poa, t_cell, rated_capacity_w, temp_coefficient)
    return np.clip(np.asarray(pdc, float), 0, None), np.asarray(t_cell, float)


# --------------------------------------------------------------------------- validation metadata
def metadata_path(site_id: str):
    from src.registry import site_dir
    return site_dir(site_id) / f"{PHYSICS_MODEL_NAME}.json"


@lru_cache(maxsize=8)
def physics_metadata(site_id: Optional[str]) -> Optional[dict]:
    """``site_id``'s own physics-chain validation (None when that site has none, or no site is named)."""
    from src.utils.io import load_json
    if not site_id:
        return None
    p = metadata_path(site_id)
    return load_json(p) if p.exists() else None


def physics_domain_min(site_id: Optional[str]) -> Optional[float]:
    """Lowest plane-of-array irradiance in ``site_id``'s physics validation (None if it has none)."""
    meta = physics_metadata(site_id)
    dom = ((meta or {}).get("validity_domain") or {}).get(IRRADIANCE)
    if dom:
        return float(dom["min"])
    legacy = (meta or {}).get("gt_domain_min")
    return None if legacy is None else float(legacy)


def validated_site_at(lat: float, lon: float, tilt: float, azimuth: float) -> Optional[str]:
    """The registered site at this location and geometry whose physics chain was validated on its OWN hold-out
    (``physics_chain_validated_on_own_holdout`` in its site.json), else None. Any site can be one; none is by name."""
    from src.registry import _haversine_km, list_sites, site_metadata
    for sid in list_sites():
        m = site_metadata(sid)
        if not m.get("physics_chain_validated_on_own_holdout") or m.get("latitude") is None:
            continue
        if (_haversine_km(m["latitude"], m["longitude"], lat, lon) <= CFG.SITE_MATCH_KM
                and abs(tilt - m["tilt"]) <= 5 and abs(azimuth - m["azimuth"]) <= 5):
            return sid
    return None


def _band(gt: float, rel: dict) -> str:
    fine = gt_regime_label([gt]).iloc[0]
    if fine in rel:
        return fine
    lower = lambda k: float(k.rstrip("+").split("-")[0])  # noqa: E731
    return min((k for k in rel if k != "global"), key=lambda k: abs(lower(k) - gt))


def physics_error(gt: float, rated_capacity_w: float, *, site_id: Optional[str] = None, worst_band: bool = False
                  ) -> tuple[Optional[float], Optional[float], str]:
    """(MAE, 90 % abs-error half-width, band) from ``site_id``'s OWN validation (None without one: never borrowed)."""
    meta = physics_metadata(site_id)
    if not meta:
        return None, None, ""
    rel = meta["reliability_by_band"]
    scale = rated_capacity_w / meta["rated_capacity_w"]
    if worst_band:
        bands = [v for k, v in rel.items() if k != "global"]
        return max(v["mae"] for v in bands) * scale, max(v["q90_abs_error"] for v in bands) * scale, "worst band"
    b = _band(gt, rel)
    return rel[b]["mae"] * scale, rel[b]["q90_abs_error"] * scale, b


# --------------------------------------------------------------------------- public API
def predict_physics(gt_or_ghi: float, tamb: float, ws: float, timestamp: Optional[datetime],
                    latitude: float, longitude: float, tilt: float, azimuth: float,
                    rated_capacity_w: float, temp_coefficient: float = CFG.PHYSICS_TEMP_COEFF,
                    irradiance_is_poa: bool = False, *, utc_offset_hours: Optional[float] = None,
                    altitude: float = 0.0,
                    weather_source: WeatherSource = WeatherSource.MEASURED,
                    mode: PredictionMode = PredictionMode.CONDITIONAL, horizon_minutes: int = 0,
                    error_floor: Optional[tuple[float, float]] = None,
                    extra_notes: Optional[list[str]] = None) -> PredictionResult:
    """PVWatts prediction from site specifications alone (no training data).

    Keyword-only extras are for internal callers (``predict_dayahead``): ``error_floor`` =
    (MAE, half-width) lower bounds for the error figures, e.g. the Tier 2 floor for forecast weather.

    Raises:
        ValueError: non-positive capacity, or GHI input without a timestamp (API misuse).
    """
    if not (rated_capacity_w and rated_capacity_w > 0):
        raise ValueError("rated_capacity_w must be a positive number of watts")
    notes: list[str] = list(extra_notes or [])
    ghi = None
    if irradiance_is_poa:
        poa = float(gt_or_ghi)
        notes.append("Irradiance supplied as plane-of-array: transposition skipped.")
    else:
        if timestamp is None:
            raise ValueError("a timestamp is required to transpose GHI to the array plane")
        ghi = float(gt_or_ghi)
        if utc_offset_hours is None:               # the location's own solar-time clock, never another site's
            utc_offset_hours = round(float(longitude) / 15.0 * 4) / 4
            notes.append(f"No UTC offset given: the timestamp is read on this location's solar-time clock "
                         f"(UTC{utc_offset_hours:+g}, from longitude {float(longitude):.2f}°).")
        poa = float(poa_from_ghi([ghi], pd.DatetimeIndex([pd.Timestamp(timestamp)]), latitude, longitude, tilt,
                                 azimuth, utc_offset_hours, altitude)[0])
        notes.append(f"GHI {ghi:.0f} W/m² transposed to the plane (tilt {tilt:.0f}°, azimuth {azimuth:.0f}°; "
                     f"Erbs split + isotropic sky) = {poa:.0f} W/m².")
    pdc, t_cell = pvwatts_power([poa], [tamb], [ws], rated_capacity_w, temp_coefficient)
    raw, t_cell = float(pdc[0]), float(t_cell[0])
    notes.insert(len(extra_notes or []), f"PVWatts physics model (pvlib {pvlib.__version__}): rated capacity {rated_capacity_w:g} W, "
                    f"temperature coefficient {temp_coefficient:g}/°C, Faiman cell temperature {t_cell:.1f} °C. "
                    "No training data used.")

    from src.predict import physical_inconsistencies, result_regime
    reasons: list[OODReason] = []
    vsid = validated_site_at(latitude, longitude, tilt, azimuth)
    floor = physics_domain_min(vsid)
    if not np.isfinite(poa) or (floor is not None and poa < floor):
        reasons.append(OODReason.GT_BELOW_DOMAIN)
        notes.append(f"Plane-of-array irradiance {poa:g} W/m² is below the validated domain "
                     f"(irradiance ≥ {floor:g} W/m², the lowest value in the physics validation), the same "
                     "rule as the trained models.")
    phys = physical_inconsistencies(poa, t_cell, float(tamb), float(ws), irradiance_kind="poa")   # always in-plane here
    if phys:
        reasons.append(OODReason.PHYSICALLY_INCONSISTENT)
        notes += phys
    validated = vsid is not None
    if not validated:
        reasons.append(OODReason.SITE_EXTRAPOLATION)
        notes.append("No registered site at this location has validated the physics chain on its own hold-out: "
                     "there is no error estimate, and none is borrowed from another site.")

    hard = bool(set(reasons) & HARD_OOD_REASONS)
    pred, exp_mae, interval, extrapolated = None, None, None, False
    if hard:
        notes.append("Hard out-of-domain: predicted_pmax, expected_mae and prediction_interval are None.")
    else:
        pred = raw
        mae, half, band = physics_error(poa, rated_capacity_w, site_id=vsid) if validated else (None, None, "")
        if mae is None:
            notes.append("No error estimate: " + ("this site's physics validation is missing." if validated else
                                                  "the physics chain is unvalidated at this location."))
        else:
            if error_floor is not None:
                mae, half = max(mae, error_floor[0]), max(half, error_floor[1])
            exp_mae, interval = float(mae), (max(0.0, pred - half), pred + half)
            meta = physics_metadata(vsid)
            extrapolated = (not validated or weather_source is not WeatherSource.MEASURED
                            or abs(rated_capacity_w - meta["rated_capacity_w"]) > 1e-9)
            notes.append(f"expected_mae from site {vsid}'s own validation (measured weather, band '{band}', capacity "
                         f"{meta['rated_capacity_w']:g} W assumed), scaled to {rated_capacity_w:g} W"
                         + (f", floored at {error_floor[0]:.1f} W for non-measured weather" if error_floor else "")
                         + ". Interval = 90th percentile of absolute error.")
    inputs = FeatureVector(gt=poa, temp_mid_avg=t_cell, tamb=float(tamb), ws=float(ws), timestamp=timestamp,
                           extras={"ghi": ghi, "rated_capacity_w": float(rated_capacity_w),
                                   "temp_coefficient": float(temp_coefficient), "irradiance_is_poa": irradiance_is_poa})
    return PredictionResult(
        predicted_pmax=pred, mode=mode, horizon_minutes=horizon_minutes, inputs=inputs,
        model_name=PHYSICS_MODEL_NAME, model_version=pvlib.__version__, in_domain=not reasons,
        ood_reasons=reasons or [OODReason.NONE], expected_mae=exp_mae, prediction_interval=interval,
        regime=result_regime(poa) if np.isfinite(poa) else None, notes=notes,
        expected_mae_extrapolated=extrapolated, weather_source=weather_source)


# --------------------------------------------------------------------------- validation (Task 2)
def validate(capacity_w: Optional[float] = None) -> dict:
    """Run PVWatts over the full 2010 record with MEASURED weather and compare with measured Pmax.

    Measured Gt is plane-of-array (``CFG.GT_IS_POA``), so transposition is skipped; the cell
    temperature is the Faiman estimate from Gt, Tamb and WS (as in deployment), with the measured
    module temperature reported as a diagnostic. Rows: trainable (unflagged) rows, the same rows
    every trained model is scored on. Writes the metadata sidecar and ``results/physics_validation.json``.
    """
    from src.clean import load_clean
    from src.evaluate import evaluate, regression_metrics
    from src.features import evaluation_context
    from src.models import RESULTS_DIR
    from src.splits import holdout_days
    from src.utils.io import load_json, save_json

    df = load_clean()
    dev_idx, test_idx = holdout_days(df)                         # identical split to every trained model
    tr = df.loc[df["is_trainable"]]
    ctx = evaluation_context(tr)
    y = tr[CFG.TARGET].to_numpy(float)
    is_test = tr.index.isin(test_idx)
    temp_edges = list(np.quantile(tr.loc[~is_test, MODULE_TEMP], [0.25, 0.5, 0.75]))
    mean_y = float(y.mean())

    def run(cap: float, label: str) -> dict:
        pred, _ = pvwatts_power(tr[IRRADIANCE], tr[AMBIENT_TEMP], tr[WIND_SPEED], cap)
        out = {"rated_capacity_w": cap}
        for name, m in (("all", np.ones(len(tr), bool)), ("test", is_test)):
            res = evaluate(label, y[m], pred[m], ctx.loc[m], temp_edges=temp_edges)
            out[name] = {"result": res, "nmae_pct": 100 * res.mae / float(y[m].mean()),
                         "bias": float(np.mean(pred[m] - y[m]))}
        return out, pred

    if capacity_w is None:                         # the frozen evaluation's site: its own recorded capacity
        from src.registry import site_metadata
        capacity_w = float(site_metadata(CFG.FROZEN_EVALUATION_SITE_ID)["rated_capacity_w"])
    base, pred = run(capacity_w, PHYSICS_MODEL_NAME)
    sens = {f"{f:.0%}": run(capacity_w * f, f"{PHYSICS_MODEL_NAME}@{f:.0%}")[0] for f in CFG.PHYSICS_CAPACITY_SENSITIVITY}
    measured_t = pvlib.pvsystem.pvwatts_dc(tr[IRRADIANCE].to_numpy(float), tr[MODULE_TEMP].to_numpy(float),
                                           capacity_w, CFG.PHYSICS_TEMP_COEFF)
    diag_measured_temp = regression_metrics(y, np.asarray(measured_t, float))
    implied_scale = float(np.sum(y * pred) / np.sum(pred * pred))      # least-squares, diagnostic only

    lab = gt_regime_label(tr[IRRADIANCE]).to_numpy()
    err = np.abs(pred - y)
    rel = {"global": {"mae": float(err.mean()), "q90_abs_error": float(np.quantile(err, 0.9)), "n": int(len(err))}}
    for b in np.unique(lab):
        e = err[lab == b]
        rel[b] = {"mae": float(e.mean()), "q90_abs_error": float(np.quantile(e, 0.9)), "n": int(len(e))}

    cond = load_json(RESULTS_DIR / "conditional_env_time.json")
    sel = next(r for r in cond["runs"] if r["name"] == cond["selected_model"])
    summary = {
        "model": PHYSICS_MODEL_NAME, "pvlib_version": pvlib.__version__,
        "rated_capacity_w": capacity_w, "capacity_assumption": "205 W from the module designation S20_REV205; "
                                                               "not recorded in the dataset",
        "temp_coefficient": CFG.PHYSICS_TEMP_COEFF, "cell_temperature_model": CFG.MODULE_TEMP_MODEL,
        "weather": "measured on site (Gt is plane-of-array: no transposition)",
        "rows": "trainable (unflagged) rows; 'test' = the held-out whole days used by every trained model",
        "n_all": int(len(tr)), "n_test": int(is_test.sum()), "mean_measured_pmax": mean_y,
        "temp_quartile_edges": temp_edges, "base": base, "sensitivity": sens,
        "diagnostic_measured_module_temp": diag_measured_temp,
        "diagnostic_implied_capacity_w": capacity_w * implied_scale,
        "trained_reference": {"model": f"conditional_env_time ({sel['name']})", "test_mae": sel["result"]["mae"]},
        "reliability_by_band": rel,
    }
    save_json(summary, RESULTS_DIR / "physics_validation.json")
    from src.validate import derived_domain
    sidecar = {"model_name": PHYSICS_MODEL_NAME, "model_version": pvlib.__version__, "task_family": "physics",
               "rated_capacity_w": capacity_w, "rated_capacity_assumed": True,
               "temp_coefficient": CFG.PHYSICS_TEMP_COEFF, "validity_domain": derived_domain(tr),
               "reliability_by_band": rel, "validated_site": CFG.FROZEN_EVALUATION_SITE_ID,
               "error_source": "all 2010 trainable rows, measured weather (no training, so no leakage)",
               "test_metrics": {"mae": base["test"]["result"].mae, "rmse": base["test"]["result"].rmse,
                                "r2": base["test"]["result"].r2, "n": base["test"]["result"].n_test}}
    save_json(sidecar, metadata_path(CFG.FROZEN_EVALUATION_SITE_ID))
    physics_metadata.cache_clear()
    log.info("Physics validation: test MAE %.2f W (trained %.2f W)", base["test"]["result"].mae, sel["result"]["mae"])
    return summary
