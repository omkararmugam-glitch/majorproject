"""Section 13 — Part B's ONLY entry point into Part A.

Every function returns a frozen ``PredictionResult``. Out-of-domain inputs never
raise: the prediction is returned with ``in_domain=False`` and the reasons, and
Part B decides whether to abstain. Part A reports facts.

Decision signals are STRUCTURED FIELDS; ``notes`` is human-readable prose only
and must never drive a decision.

OOD reason tiering (``contracts.SOFT_OOD_REASONS`` / ``contracts.HARD_OOD_REASONS``):
  * SOFT — outside training coverage; the prediction may be fine but its error is
    unvalidated: ``GT_ABOVE_RANGE`` (Gt above the training max ~1100 up to the
    physical bound 1500 W/m²), ``TEMP_OUT_OF_RANGE``, ``WS_OUT_OF_RANGE``,
    ``MULTIVARIATE`` (unusual but physically possible combination). A module at
    75 °C is physically ordinary and is flagged only because training never reached it.
  * HARD — the input is outside the validity domain or cannot occur; reject:
    ``GT_BELOW_DOMAIN`` (Gt < 100 W/m²) and ``PHYSICALLY_INCONSISTENT`` (a value
    outside the PHYSICS bounds (``src.physics``: records and the Sa envelope) — e.g.
    Gt > 1500 W/m² — or a sunlit module colder than the air at
    Gt ≥ ``CFG.PHYS_INVERSION_MIN_GT``). When the multivariate check fires on a
    physically impossible input, the reason is ``PHYSICALLY_INCONSISTENT`` instead
    of ``MULTIVARIATE``.

Error estimate — three states (``expected_mae``, ``prediction_interval``,
``expected_mae_extrapolated``):
  1. In domain: CV MAE and 90 % split-conformal interval for the input's irradiance
     regime; ``expected_mae_extrapolated = False``.
  2. Soft OOD only: the same figures for the nearest validated regime are returned,
     with ``expected_mae_extrapolated = True`` — usable, but not validated here.
  3. Any hard reason: ``predicted_pmax = None``, ``expected_mae = None``,
     ``prediction_interval = None``, ``expected_mae_extrapolated = False`` — no number is
     returned at all, so a hard-rejected input cannot be reported by accident.

Conventions:
  * ``ood_reasons == [OODReason.NONE]`` when in domain.
  * ``used_fallback`` / ``fallback_reason``: True / "insufficient_history" when a
    forecast could not apply the trained model and returned persistence.
  * HISTORICAL only: ``in_sample`` (True if the day was used for training),
    ``measured_actual_available`` and ``observed_pmax``.
  * Predictions are clipped to the site's power bounds (``meta["power_bounds"]``; the 2010
    own model record, else no upper clip); clipping is noted.
  * Validity domain: irradiance below the site's DERIVED minimum (``meta["validity_domain"]``,
    the lowest irradiance in its training data; 100.0113 W/m² for 2010) is ``GT_BELOW_DOMAIN``.
    Physical bounds (constants) are a different thing: what can occur at all.
  * ``regime``: "low_irradiance" (< 300), "mid" (300–600), "high_irradiance" (≥ 600 W/m²).

Model variants (extension): the ACTIVE conditional models are the non-solar ones
(``conditional_env``, ``conditional_env_time``): the solar variants showed no test gain and
Gt is already plane-of-array (decision recorded in artifacts/dayahead_extension.md). Each
forecast horizon uses ``forecast_h{h}_solar`` only if it passes ``promotion_decision``
(lower mean CV MAE AND a win on a strict majority of paired CV folds). Earlier models are
kept on disk.

Unvalidated site: when ``site_not_validated`` fires, ``expected_mae`` and the interval are
floored at the WORST stored Tier 2 band, so an unvalidated location can never look more
reliable than the inferred site.

Site registry and physics fallback: models are keyed by site (``src.registry``). Day-ahead
requests resolve to a registered site's own model; with no registered site the PVWatts physics
model (``src.physics_model``, no training data) is used, stated in ``notes`` and
``model_name="pvwatts_physics"`` — never a silent substitution.

Weather source (``weather_source``): ``measured`` for every on-site / user-supplied input,
``forecast`` for ``predict_dayahead`` / ``predict_day_profile`` (Open-Meteo forecast).
Day-ahead error estimates come from the TIER 2 experiment (ERA5 inputs, ``src/tier2.py``),
which is a LOWER BOUND on forecast error, so ``expected_mae_extrapolated=True`` whenever a
figure is given. A weather-service failure never raises: the result has
``used_fallback=True``, ``fallback_reason="weather_unavailable"`` and a NaN prediction.

Only API misuse raises: an untrained forecast horizon, an empty history frame, or
a historical timestamp that is not in the dataset.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.contracts import (HARD_OOD_REASONS, FeatureVector, OODReason, PredictionMode, PredictionResult,
                           WeatherSource)
from src.evaluate import gt_regime_label
from src.features import conditional_features, forecast_features
from src.models import load_model
from src.schema import AMBIENT_TEMP, ENV_COLUMNS, IRRADIANCE, MODULE_TEMP, WIND_SPEED
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

BASE_COLS = ENV_COLUMNS
RECONSTRUCTED_CSV = CFG.CLEAN_PARQUET.parent / "reconstructed_pmax.csv"
FALLBACK_INSUFFICIENT_HISTORY = "insufficient_history"
FALLBACK_WEATHER_UNAVAILABLE = "weather_unavailable"
FALLBACK_NO_SITE_MODEL = "no_model_for_site"      # unregistered site and no capacity for the physics fallback
FALLBACK_INPUT_REJECTED = "input_data_rejected"   # A8: the inputs did not survive the cleaning layer
def energy_exclusion_note(meta: Optional[dict]) -> str:
    """The energy caveat, DERIVED from the model's own validity domain (src.ingestion.caveats): present only when
    that domain excludes part of the day; for a domain starting at 0 W/m² there is nothing to say."""
    from src.ingestion.caveats import energy_exclusion
    floor = domain_min(meta) if meta else None
    if energy_exclusion(floor) is None:
        return ""
    return (f"EXCLUDES every hour whose forecast plane-of-array irradiance is below {floor:.0f} W/m² (outside this "
            "site's validity domain): the model has no validity there, so the true daily energy is HIGHER than this "
            "figure.")


# --------------------------------------------------------------------------- caching
@lru_cache(maxsize=None)
def _model(name: str, site_id: str) -> tuple[Any, dict]:
    """Load ``site_id``'s persisted model + sidecar once per process (keyed on the site: never another site's)."""
    from src.registry import _sid
    log.info("Loading model %s (site %s)", name, _sid(site_id))
    return load_model(name, site_id)


def promotion_decision(incumbent: str, challengers: list[str], site_id: str = None) -> dict:
    """Promotion gate between persisted model variants (identical CV folds; test set NOT used).

    A challenger replaces the incumbent only if it has a lower mean CV MAE AND a lower MAE
    on a strict majority of the paired CV folds. Among passing challengers the lowest mean
    CV MAE wins. Returns the decision with the evidence.
    """
    from src.models import model_paths
    from src.utils.io import load_json

    def meta(n):
        p = model_paths(n, site_id)[1]
        return load_json(p) if p.exists() else None
    inc = meta(incumbent)
    if inc is None:
        raise FileNotFoundError(f"incumbent {incumbent} is not trained")
    evidence, passing = {}, []
    for c in challengers:
        m = meta(c)
        if m is None:
            continue
        wins = sum(a < b for a, b in zip(m["cv_fold_mae"], inc["cv_fold_mae"]))
        ok = m["cv_mae_mean"] < inc["cv_mae_mean"] and wins > len(inc["cv_fold_mae"]) / 2
        evidence[c] = {"cv_mae": m["cv_mae_mean"], "folds_won": wins, "n_folds": len(inc["cv_fold_mae"]),
                       "promoted_eligible": ok}
        if ok:
            passing.append((m["cv_mae_mean"], c))
    chosen = min(passing)[1] if passing else incumbent
    return {"chosen": chosen, "incumbent": incumbent, "incumbent_cv_mae": inc["cv_mae_mean"],
            "challengers": evidence,
            "rule": "lower mean CV MAE AND wins a strict majority of paired CV folds"}


def _cv_best(names: list[str], site_id: str) -> str:
    """Incumbent = ``names[0]``; challengers are promoted only through ``promotion_decision`` (per site)."""
    return promotion_decision(names[0], list(names[1:]), site_id)["chosen"]


ACTIVE_TIMED_CONDITIONAL = "conditional_env_time"   # non-solar; see module docstring


@lru_cache(maxsize=1)
def timed_conditional_model() -> str:
    """The time-aware conditional model used when a timestamp is supplied (non-solar, by decision)."""
    return ACTIVE_TIMED_CONDITIONAL


@lru_cache(maxsize=None)
def forecast_model(horizon: int, site_id: str = None) -> str:
    """``site_id``'s short-horizon forecaster for ``horizon`` (its lags model unless its solar variant was promoted)."""
    return _cv_best([f"forecast_h{horizon}", f"forecast_h{horizon}_solar"], site_id)


def _clean_frame(site_id: str) -> pd.DataFrame:
    """The site's cleaned record (src.site_data: cached per site and file mtime)."""
    from src.site_data import load_site_clean
    return load_site_clean(site_id)


@lru_cache(maxsize=None)
def _test_days(site_id: str) -> frozenset:
    """Calendar days held out from training at the site (identical split to models.train_and_compare)."""
    from src.splits import holdout_days
    df = _clean_frame(site_id)
    _, test_idx = holdout_days(df)
    return frozenset(df.loc[test_idx, CFG.TIME_COL].dt.normalize())


@lru_cache(maxsize=None)
def _persistence_by_regime(horizon: int) -> dict:
    """Persistence baseline's held-out test MAE per Gt regime (for fallback notes only)."""
    from src.models import RESULTS_DIR
    from src.utils.io import load_json
    s = load_json(RESULTS_DIR / f"forecast_h{horizon}.json")
    r = next(r for r in s["runs"] if r["name"] == "persistence")["result"]
    return {"global": r["mae"], **{k.split(":", 1)[1]: v["mae"] for k, v in r["by_regime"].items()
                                   if k.startswith("gt:")}}


# --------------------------------------------------------------------------- OOD
def result_regime(gt: float) -> str:
    """Coarse regime label for ``PredictionResult.regime``."""
    lo, hi = CFG.RESULT_REGIME_EDGES
    return "low_irradiance" if gt < lo else ("mid" if gt < hi else "high_irradiance")


def domain_min(meta: dict) -> Optional[float]:
    """Lowest irradiance the model has seen (derived from the site's training data)."""
    dom = (meta.get("validity_domain") or {}).get(IRRADIANCE)
    if dom:
        return float(dom["min"])
    legacy = meta.get("gt_domain_min")            # models trained before the derived domain existed
    return None if legacy is None else float(legacy)


def power_bounds(meta: Optional[dict]) -> tuple[float, float]:
    """The site's physical power bounds (used for clipping), from ITS model record. When not recorded: power is
    non-negative (PHYSICS) and no upper clip is applied; no other site's bound is used."""
    b = (meta or {}).get("power_bounds")
    return (float(b[0]), float(b[1])) if b else (0.0, float("inf"))


def _num(v) -> float:
    """Record an input value in FeatureVector (NaN = not supplied for this site; never fed to a model)."""
    return float("nan") if v is None else float(v)


_RANGE_REASON = {"irradiance": OODReason.GT_ABOVE_RANGE, "gt_lag": OODReason.GT_ABOVE_RANGE,
                 "gt_mean": OODReason.GT_ABOVE_RANGE, "module_temp": OODReason.TEMP_OUT_OF_RANGE,
                 "ambient_temp": OODReason.TEMP_OUT_OF_RANGE, "wind_speed": OODReason.WS_OUT_OF_RANGE}


def _reason_for(feature: str) -> Optional[OODReason]:
    for prefix, reason in _RANGE_REASON.items():
        if feature == prefix or (prefix.endswith(("lag", "mean")) and feature.startswith(prefix)):
            return reason
    return None


def physical_inconsistencies(gt: float, temp_mid_avg: float, tamb: float, ws: float,
                             irradiance_kind: Optional[str] = None) -> list[str]:
    """Return descriptions of physically impossible aspects of the input (empty if none).

    PHYSICS bounds only (src.physics): temperature and wind records, and for irradiance the physically-possible
    envelope with no time or place (src.physics.irradiance_bounds: POA <= max Sa + 100; GHI <= 1.5 max Sa + 100),
    chosen by the site's own irradiance kind. No fixed irradiance ceiling. Plus: a sunlit module cannot be colder
    than the air at Gt >= ``PHYS_INVERSION_MIN_GT``. Gt below the domain floor is handled separately.
    """
    from src import physics as PH
    out: list[str] = []
    bounds = {**PH.bounds(), IRRADIANCE: PH.irradiance_bounds(irradiance_kind)}
    vals = {IRRADIANCE: gt, MODULE_TEMP: temp_mid_avg, AMBIENT_TEMP: tamb, WIND_SPEED: ws}
    for col, v in vals.items():
        if v is None:
            continue                          # optional input not used at this site
        lo, hi = bounds[col]
        if not np.isfinite(v):
            out.append(f"{col} is not a finite number.")
        elif col == "irradiance" and v < lo:
            out.append(f"Gt = {v:g} W/m² is below the radiometer floor {lo:g} W/m² (Long & Dutton).")
        elif (col != "irradiance" and v < lo) or v > hi:
            out.append(f"{col} = {v:g} is outside the physical bounds [{lo:g}, {hi:.0f}].")
    if (np.isfinite(gt) and gt >= CFG.PHYS_INVERSION_MIN_GT and temp_mid_avg is not None and tamb is not None
            and temp_mid_avg < tamb):
        out.append(f"Module temperature {temp_mid_avg:g} °C is below ambient {tamb:g} °C at Gt = {gt:g} W/m²: "
                   "a sunlit module cannot be colder than the air (no trainable row shows this at "
                   f"Gt ≥ {CFG.PHYS_INVERSION_MIN_GT:g}).")
    return out


def _irradiance_kind(meta: Optional[dict]) -> Optional[str]:
    """The irradiance kind (poa / ghi) FITTED for the model's own site, or None (the looser envelope applies)."""
    sid = (meta or {}).get("site_id")
    if not sid:
        return None
    try:
        from src.fitted import load
        k = load(sid).maybe("irradiance_kind")
    except Exception:  # noqa: BLE001  (a site without a fitted store)
        return None
    return k if k in ("poa", "ghi") else None


def detect_ood(x: pd.Series, base: dict[str, float], meta: dict) -> tuple[list[OODReason], list[str]]:
    """Run the domain, physical-consistency, per-feature range and multivariate checks.

    ``base`` holds the raw environmental inputs present (canonical names) at the prediction (or
    forecast-origin) time; irradiance is always present.

    Returns:
        ``(reasons, notes)``; reasons is empty when in domain.
    """
    reasons: list[OODReason] = []
    notes: list[str] = []
    gt = base[IRRADIANCE]
    floor = domain_min(meta)
    if not np.isfinite(gt) or (floor is not None and gt < floor):
        reasons.append(OODReason.GT_BELOW_DOMAIN)
        notes.append(f"Irradiance {gt:g} W/m² is below the validity domain (irradiance ≥ {floor:g} W/m², the "
                     "lowest value in this site's training data); the model has never seen such conditions.")
    excl = {x["regime"]: x for x in meta.get("domain_exclusions") or []}
    if excl and np.isfinite(gt):
        reg = str(gt_regime_label([gt]).iloc[0])
        if reg in excl:
            reasons.append(OODReason.REGIME_EXCLUDED)
            notes.append(f"Irradiance {gt:g} W/m² is in the {reg} W/m² regime, outside this model's validity domain: "
                         f"{excl[reg]['why']}, so too little clean data remains there to predict from.")
    phys = physical_inconsistencies(gt, base.get(MODULE_TEMP), base.get(AMBIENT_TEMP), base.get(WIND_SPEED),
                                    _irradiance_kind(meta))
    if phys:
        reasons.append(OODReason.PHYSICALLY_INCONSISTENT)
        notes += phys
    for f, rng in meta["feature_ranges"].items():
        v = float(x[f])
        if rng["min"] <= v <= rng["max"]:
            continue
        side = "below" if v < rng["min"] else "above"
        reason = _reason_for(f)
        if reason is OODReason.GT_ABOVE_RANGE and side == "below":
            reason = None                     # low Gt is covered by GT_BELOW_DOMAIN
        if reason is not None and reason not in reasons:
            reasons.append(reason)
        notes.append(f"{f} = {v:.4g} is {side} the training range [{rng['min']:.4g}, {rng['max']:.4g}].")
    m = meta.get("mahalanobis")
    if m:
        a = np.array([float(x[c]) for c in m["features"]]) - np.array(m["mean"])
        d = float(np.sqrt(a @ np.array(m["cov_inv"]) @ a))
        if d > m["threshold"]:
            msg = (f"Mahalanobis distance {d:.2f} of ({', '.join(m['features'])}) exceeds the training "
                   f"{100 * m['quantile']:g}th percentile {m['threshold']:.2f}")
            if phys:
                notes.append(msg + "; attributed to the physical inconsistency above.")
            else:
                reasons.append(OODReason.MULTIVARIATE)
                notes.append(msg + ": unusual but physically possible combination of conditions.")
    return reasons, notes


A7_NOTE = "A7_NO_VALID_INTERVAL"


def _nearest_validated_regime(gt: float, meta: dict) -> str:
    """The input's Gt regime if it was validated, else the validated regime nearest in Gt."""
    fine = gt_regime_label([gt]).iloc[0]
    regimes = [k for k in meta["validation_mae_by_regime"] if k != "global"]
    if fine in regimes:
        return fine
    lower = lambda k: float(k.rstrip("+").split("-")[0])  # noqa: E731
    return min(regimes, key=lambda k: abs(lower(k) - gt))


def _reliability(gt: float, pred: float, meta: dict) -> tuple[float, tuple, list[str]]:
    """expected_mae, interval and note for the input's (nearest validated) Gt regime."""
    fine = _nearest_validated_regime(gt, meta)
    mae = meta["validation_mae_by_regime"][fine]
    halves = meta["conformal"]["half_width_by_regime"]
    half = halves.get(fine, halves["global"])
    lo, hi = power_bounds(meta)
    if half is None:                                   # too few clean calibration rows in this regime: no interval
        n = (meta["conformal"].get("calibration_rows_by_regime") or {}).get(fine, 0)
        need = meta["conformal"].get("min_calibration_rows")
        return float(mae), None, [f"{A7_NOTE}: Gt regime '{fine}' retains {n} clean calibration rows; a "
                                  f"{100 * (1 - meta['conformal']['alpha']):.0f}% interval needs at least {need} "
                                  "((1 - alpha) / alpha). CV MAE for the regime is shown; no interval is issued."]
    note = (f"{100 * (1 - meta['conformal']['alpha']):.0f}% split-conformal interval and CV MAE for Gt regime "
            f"'{fine}' (half-width {half:.2f} W).")
    return float(mae), (max(lo, pred - half), min(hi, pred + half)), [note]


def _reliability_tier2(gt: float, pred: float, meta: dict, site_unvalidated: bool = False
                       ) -> tuple[Optional[float], Optional[tuple], list[str]]:
    """Tier 2 (ERA5-input) MAE and 90 % absolute-error band for the input's nearest regime.

    ``site_unvalidated``: floor both at the WORST stored band — an unvalidated location can
    never carry a smaller error figure than the validated site."""
    t2 = meta.get("tier2")
    if not t2:
        return None, None, ["No Tier 2 figures in the model metadata (run scripts/run_tier2_experiment.py); "
                            "no error estimate available for gridded-weather inputs."]
    rel = t2["reliability_by_input_regime"]
    fine = _nearest_validated_regime(gt, {"validation_mae_by_regime": rel})
    r = rel[fine]
    lo, hi = power_bounds(meta)
    mae, half = float(r["mae"]), float(r["q90_abs_error"])
    note = (f"expected_mae is the TIER 2 MAE (model on ERA5 reanalysis inputs, held-out 2010 days) for input Gt "
            f"regime '{fine}' = {mae:.1f} W; interval = ±{half:.1f} W (90th percentile of "
            "Tier 2 absolute error). Tier 2 is a LOWER BOUND: forecast weather is less accurate than reanalysis.")
    notes = [note]
    if site_unvalidated:
        bands = [v for k, v in rel.items() if k != "global"] or [rel["global"]]
        worst_mae, worst_half = max(v["mae"] for v in bands), max(v["q90_abs_error"] for v in bands)
        if not (np.isfinite(worst_mae) and np.isfinite(worst_half)):
            return None, None, notes + ["Unvalidated site and no finite Tier 2 floor: no error estimate."]
        mae, half = max(mae, worst_mae), max(half, worst_half)
        notes.append(f"Unvalidated site: expected_mae and interval FLOORED at the worst Tier 2 band "
                     f"(MAE {worst_mae:.1f} W, ±{worst_half:.1f} W); the true error there is unknown and likely larger.")
    return mae, (max(lo, pred - half), min(hi, pred + half)), notes


def _finish(raw_pred: float, *, mode: PredictionMode, horizon: int, inputs: FeatureVector, meta: dict,
            model_name: str, gt_for_regime: float, reasons: list[OODReason], notes: list[str],
            weather_source: WeatherSource = WeatherSource.MEASURED) -> PredictionResult:
    """Clip, attach the three-state reliability fields and build the frozen result.

    For gridded weather (``weather_source != MEASURED``) the error figures come from the
    Tier 2 experiment and are always flagged ``expected_mae_extrapolated=True`` when given.
    """
    lo, hi = power_bounds(meta)
    hard = bool(set(reasons) & HARD_OOD_REASONS)
    pred = float(np.clip(raw_pred, lo, hi)) if np.isfinite(raw_pred) else float("nan")
    if not hard and np.isfinite(raw_pred) and pred != raw_pred:
        notes.append(f"Raw model output {raw_pred:.2f} W clipped to physical bounds [{lo:g}, {hi:g}] W.")
    head = [f"Model {meta['model_name']} ({meta['task_family']}, {meta.get('feature_set')}), "
            f"selected by {meta.get('selection_rule')}."]
    extrapolated = False
    if hard:
        pred, exp_mae, interval = None, None, None
        notes.append("Hard out-of-domain: predicted_pmax, expected_mae and prediction_interval are None — the "
                     "input is outside the validity domain or physically impossible, so no number is returned.")
    elif weather_source is not WeatherSource.MEASURED:
        exp_mae, interval, rel = _reliability_tier2(gt_for_regime, pred, meta,
                                                    site_unvalidated=OODReason.SITE_EXTRAPOLATION in reasons)
        notes += rel
        extrapolated = exp_mae is not None
    else:
        exp_mae, interval, rel = _reliability(gt_for_regime, pred, meta)
        notes += rel
        if reasons:
            extrapolated = True
            notes.append("Soft out-of-domain: expected_mae and interval are those of the nearest validated "
                         "regime and are NOT validated for this input (expected_mae_extrapolated=True).")
    return PredictionResult(
        predicted_pmax=pred, mode=mode, horizon_minutes=horizon, inputs=inputs,
        model_name=model_name, model_version=meta["model_version"],
        in_domain=not reasons, ood_reasons=list(reasons) or [OODReason.NONE],
        expected_mae=exp_mae, prediction_interval=interval, regime=result_regime(gt_for_regime),
        feature_contributions=None, notes=head + notes, expected_mae_extrapolated=extrapolated,
        weather_source=weather_source)


# --------------------------------------------------------------------------- public API
def predict_conditional(gt: float, temp_mid_avg: Optional[float] = None, tamb: Optional[float] = None,
                        ws: Optional[float] = None, timestamp: Optional[datetime] = None,
                        site_id: str = None) -> PredictionResult:
    """PV performance model: Pmax from measured environmental inputs at ONE site (what-if).

    With ``timestamp`` the time-aware model (``timed_conditional_model()``: the incumbent
    ``conditional_env_time`` unless a solar variant passed the promotion gate) is used, without it the environment-only model
    (``conditional_env``). Never raises on out-of-domain values.

    ``site_id`` names the registered site whose own model, validity domain and calibration are used (required:
    there is no default site); the result's ``model_name`` is ``name@site_id``.

    Optional inputs (module/ambient temperature, wind) may be ``None`` only when the site's model
    was trained without them (reduced feature set); otherwise ``ValueError`` names the missing input.

    Returns:
        ``PredictionResult`` with ``mode=CONDITIONAL`` and ``horizon_minutes=0``.
    """
    name = timed_conditional_model() if timestamp is not None else "conditional_env"
    from src.registry import _sid
    _sid(site_id)
    if timestamp is not None:
        # prediction v2: the pre-registered selected PV performance model, wherever THIS site has one on disk.
        from src.interval_runtime import PERFORMANCE_MODEL_V2
        from src.models import model_paths
        if model_paths(PERFORMANCE_MODEL_V2, site_id)[0].exists():
            name = PERFORMANCE_MODEL_V2
    model, meta = _model(name, site_id)
    fs = meta["feature_set"]
    supplied = {IRRADIANCE: gt, MODULE_TEMP: temp_mid_avg, AMBIENT_TEMP: tamb, WIND_SPEED: ws}
    base = {k: float(v) for k, v in supplied.items() if v is not None}
    row = pd.DataFrame({**{k: [v] for k, v in base.items()},
                        CFG.TIME_COL: [pd.Timestamp(timestamp) if timestamp else pd.NaT]})
    from src.registry import site_geometry_or_none
    X = conditional_features(row, fs, features=meta["features"],              # same code path as training
                             site=site_geometry_or_none(site_id))
    reasons, notes = detect_ood(X.iloc[0], base, meta)
    raw = float(model.predict(X)[0])
    if timestamp is None:
        notes.append("No timestamp supplied: environment-only model used (no time-of-day/season features).")
    notes.insert(0, f"Site: '{site_id}' (performance model trained on that site's own history; validity domain "
                    "and calibration from that site's data).")
    inputs = FeatureVector(gt=base[IRRADIANCE], temp_mid_avg=_num(base.get(MODULE_TEMP)),
                           tamb=_num(base.get(AMBIENT_TEMP)), ws=_num(base.get(WIND_SPEED)), timestamp=timestamp,
                           extras={c: float(X.iloc[0][c]) for c in X.columns if c not in BASE_COLS})
    return _finish(raw, mode=PredictionMode.CONDITIONAL, horizon=0, inputs=inputs, meta=meta,
                   model_name=_site_label(name, site_id), gt_for_regime=base[IRRADIANCE], reasons=reasons, notes=notes)


def predict_forecast(history_df: pd.DataFrame, horizon_minutes: int, site_id: str = None) -> PredictionResult:
    """Predict ``Pmax(t + horizon)`` from history up to t = the last timestamp of ``history_df``.

    ``history_df`` needs canonical columns timestamp, irradiance, power and the environmental
    inputs the model uses (and optionally is_trainable). If the 50-minute lag window before t is incomplete,
    crosses midnight or touches a flagged row, the trained model cannot be applied:
    ``Pmax(t)`` (plain persistence) is returned with ``used_fallback=True``,
    ``fallback_reason="insufficient_history"``, ``model_name="persistence"`` and
    ``in_domain=False``.

    Raises:
        ValueError: untrained horizon or empty history (API misuse, not OOD input).
    """
    if horizon_minutes not in CFG.FORECAST_HORIZONS:
        raise ValueError(f"horizon {horizon_minutes} not trained; choose from {CFG.FORECAST_HORIZONS}")
    if history_df is None or history_df.empty:
        raise ValueError("history_df is empty")
    name = forecast_model(horizon_minutes, site_id)
    model, meta = _model(name, site_id)
    hist = history_df.sort_values(CFG.TIME_COL).reset_index(drop=True)
    has_flags = "is_trainable" in hist
    from src.registry import site_geometry_or_none
    X_all, valid = forecast_features(hist, horizon_minutes, require_trainable_history=has_flags,
                                     feature_set=meta["feature_set"], site=site_geometry_or_none(site_id))
    last = hist.index[-1]
    x, origin = X_all.loc[last], hist.loc[last]
    base = {c: float(origin[c]) for c in BASE_COLS if c in hist.columns}
    target_time = origin[CFG.TIME_COL] + pd.Timedelta(minutes=horizon_minutes)
    notes = [f"Forecast origin t = {origin[CFG.TIME_COL]}, target t+h = {target_time}."]
    if not has_flags:
        notes.append("history_df has no is_trainable column: lag rows were not quality-checked.")
    inputs = FeatureVector(gt=base[IRRADIANCE], temp_mid_avg=_num(base.get(MODULE_TEMP)),
                           tamb=_num(base.get(AMBIENT_TEMP)), ws=_num(base.get(WIND_SPEED)),
                           timestamp=origin[CFG.TIME_COL].to_pydatetime(),
                           extras={c: float(x[c]) for c in X_all.columns if c not in BASE_COLS})

    if not bool(valid.loc[last]):
        missing = [c for c in X_all.columns if not np.isfinite(x[c])]
        fine = gt_regime_label([base["irradiance"]]).iloc[0]
        p_mae = _persistence_by_regime(horizon_minutes).get(fine)
        notes.insert(0, "Trained forecaster not applied: the lag window [t-50 min, t] is incomplete, crosses "
                        "midnight or contains a flagged row; plain persistence Pmax(t) returned. "
                        f"Unavailable features: {missing or 'flagged rows in window'}."
                        + (f" For reference, persistence's held-out test MAE in Gt regime '{fine}' at this "
                           f"horizon was {p_mae:.2f} W." if p_mae is not None else ""))
        raw = float(origin[CFG.TARGET]) if pd.notna(origin[CFG.TARGET]) else float("nan")
        if not np.isfinite(raw):
            notes.insert(1, "Pmax(t) is also missing: no forecast can be produced (predicted_pmax is None).")
        reasons = []
        floor = domain_min(meta)
        if not (np.isfinite(base[IRRADIANCE]) and (floor is None or base[IRRADIANCE] >= floor)):
            reasons.append(OODReason.GT_BELOW_DOMAIN)
        if physical_inconsistencies(gt=base[IRRADIANCE], temp_mid_avg=base.get(MODULE_TEMP),
                                    tamb=base.get(AMBIENT_TEMP), ws=base.get(WIND_SPEED),
                                    irradiance_kind=_irradiance_kind(meta)):
            reasons.append(OODReason.PHYSICALLY_INCONSISTENT)
        lo, hi = power_bounds(meta)
        if reasons:
            notes.append("Hard out-of-domain at the origin: predicted_pmax is None.")
        value = float(np.clip(raw, lo, hi)) if (np.isfinite(raw) and not reasons) else None
        return PredictionResult(
            predicted_pmax=value,
            mode=PredictionMode.FORECAST, horizon_minutes=horizon_minutes, inputs=inputs,
            model_name="persistence", model_version=meta["model_version"], in_domain=False,
            ood_reasons=reasons, expected_mae=None, prediction_interval=None,
            regime=result_regime(base["irradiance"]), feature_contributions=None, notes=notes,
            used_fallback=True, fallback_reason=FALLBACK_INSUFFICIENT_HISTORY)

    X = X_all.loc[[last], meta["features"]]
    reasons, ood_notes = detect_ood(X.iloc[0], base, meta)
    notes += ood_notes
    floor = domain_min(meta)
    notes.append("Irradiance at the target time is unknown and NOT used; the model trained only on targets "
                 f"with irradiance ≥ {floor:g} W/m², so a target falling at dusk/dawn is outside what it has seen."
                 if floor is not None else "Irradiance at the target time is unknown and NOT used.")
    raw = float(model.predict(X)[0])
    return _finish(raw, mode=PredictionMode.FORECAST, horizon=horizon_minutes, inputs=inputs, meta=meta,
                   model_name=_site_label(name, site_id), gt_for_regime=base["irradiance"], reasons=reasons,
                   notes=[f"Site: {site_id}."] + notes)


def predict_historical(timestamp: datetime, site_id: str = None) -> PredictionResult:
    """Reconstruct the conditional (time-aware) prediction for a timestamp present in the dataset.

    Structured fields: ``in_sample`` (the day was used for training),
    ``measured_actual_available`` and ``observed_pmax``. A reconstruction for a row
    with no measurement must never be presented as a measurement.

    Raises:
        LookupError: the timestamp is not in the dataset (no inputs exist for it).
    """
    df = _clean_frame(site_id)
    ts = pd.Timestamp(timestamp)
    hit = df.loc[df[CFG.TIME_COL] == ts]
    if hit.empty:
        raise LookupError(f"{ts} is not in the cleaned record of site {site_id}")
    r = hit.iloc[0]
    opt = {c: (float(r[c]) if c in r.index else None) for c in (MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)}
    base = predict_conditional(float(r[IRRADIANCE]), opt[MODULE_TEMP], opt[AMBIENT_TEMP], opt[WIND_SPEED],
                               timestamp=ts.to_pydatetime(), site_id=site_id)
    notes = list(base.notes)
    actual = r[CFG.TARGET]
    has_actual = bool(pd.notna(actual))
    if has_actual and base.predicted_pmax is not None:
        notes.append(f"Observed Pmax = {actual:.0f} W; prediction error = {base.predicted_pmax - actual:+.2f} W.")
    elif has_actual:
        notes.append(f"Observed Pmax = {actual:.0f} W; no prediction (hard out-of-domain input).")
    else:
        notes.append("No measured Pmax exists for this timestamp (I-V tracer outage): the value is a model "
                     "reconstruction, not a measurement.")
    if r["quality_flag"]:
        notes.append(f"Row quality_flag = '{r['quality_flag']}': excluded from training and evaluation.")
    in_sample = ts.normalize() not in _test_days(site_id)
    notes.append("Training day: comparison is in-sample and optimistic." if in_sample
                 else "Held-out day: comparison is out-of-sample.")
    return replace(base, mode=PredictionMode.HISTORICAL, notes=notes, in_sample=in_sample,
                   measured_actual_available=has_actual,
                   observed_pmax=float(actual) if has_actual else None)


# --------------------------------------------------------------------------- day-ahead (Tier 3)
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(a)))


def _to_utc(ts, offset_hours: float) -> pd.Timestamp:
    """A naive timestamp is the serving site's own local standard time (``offset_hours``); aware ones are converted."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return (t - pd.Timedelta(hours=offset_hours)).tz_localize("UTC")
    return t.tz_convert("UTC")


class _DayAheadSite:
    """Location/geometry of a day-ahead request plus the clock convention used for the model.

    ``ref`` is the registered site whose model is used (default: the inferred 2010 site). Time
    features were learned in that site's clock. At another longitude the model is fed an
    *equivalent site clock* with the same solar time:
    tau = UTC + offset_ref + (lon − lon_ref)/15 h; solar geometry is computed consistently with it.
    Display times are always the inferred 2010 site's wall clock (UTC+5:30).
    """

    def __init__(self, latitude, longitude, tilt, azimuth, ref: Optional[dict] = None):
        if None in (latitude, longitude, tilt, azimuth):
            raise ValueError("a day-ahead request needs latitude, longitude, tilt and azimuth: no site's geometry is "
                             "assumed")
        self.lat, self.lon, self.tilt, self.azimuth = float(latitude), float(longitude), float(tilt), float(azimuth)
        # the serving site's own recorded altitude; a location with no site: sea level (pvlib's reference)
        self.altitude = float((ref or {}).get("altitude_m") or 0.0)
        # ref: the registered site whose model serves this location; None = no site matched (physics chain)
        r = self.ref = ref or {"site_id": None, "latitude": self.lat, "longitude": self.lon, "tilt": self.tilt,
                               "azimuth": self.azimuth, "utc_offset_hours": round(self.lon / 15.0 * 4) / 4}
        off = r.get("utc_offset_hours")
        if off is None:
            off = round(r["longitude"] / 15.0 * 4) / 4                # solar-time clock of the location itself
        self.ref_offset = off
        self.offset = off + (self.lon - r["longitude"]) / 15.0
        self.distance_km = _haversine_km(r["latitude"], r["longitude"], self.lat, self.lon)
        self.other = (self.distance_km > CFG.SITE_MATCH_KM or abs(self.tilt - r["tilt"]) > 5
                      or abs(self.azimuth - r["azimuth"]) > 5)

    def solar_kwargs(self) -> dict:
        return {"lat": self.lat, "lon": self.lon, "tilt": self.tilt, "azimuth": self.azimuth,
                "utc_offset_hours": self.offset, "altitude": self.altitude}

    def tau(self, t_utc: pd.Timestamp) -> pd.Timestamp:
        return (t_utc + pd.Timedelta(hours=self.offset)).tz_localize(None)

    def site_clock(self, tau: pd.Timestamp) -> pd.Timestamp:
        """Equivalent-site clock -> wall clock of the serving site, for display."""
        return tau - pd.Timedelta(hours=self.offset - self.ref_offset)

    def describe(self) -> str:
        return (f"{self.lat:.3f}°, {self.lon:.3f}° (tilt {self.tilt:.0f}°, azimuth {self.azimuth:.0f}°; "
                f"{self.distance_km:.0f} km from site '{self.ref['site_id']}')")


def _site_label(name: str, site_id: Optional[str]) -> str:
    """Model name as reported in results: always ``name@site_id`` (every number names its site)."""
    return f"{name}@{site_id}" if site_id else name


def _cleaning_reject(w: pd.DataFrame, targets_utc) -> Optional[dict]:
    """A8 from the cleaning layer's record on a provider frame (None when the frame carries no record)."""
    if "cleaning" not in w.attrs or "time_utc" not in w.columns:
        return None
    from src.cleaning.stage import StageResult
    return StageResult(w, w.attrs.get("quarantine", []), w.attrs["cleaning"]).reject(targets_utc)


def _empty_result(site: _DayAheadSite, target_utc: pd.Timestamp, lead: int, model_version: str, reason: str,
                  fallback_reason: str, model_name: str = "none") -> PredictionResult:
    """A no-prediction result (weather failure, or no model and no capacity for physics). Never raised."""
    nan = float("nan")
    return PredictionResult(
        predicted_pmax=None, mode=PredictionMode.FORECAST, horizon_minutes=lead,
        inputs=FeatureVector(gt=nan, temp_mid_avg=nan, tamb=nan, ws=nan,
                             timestamp=site.site_clock(site.tau(target_utc)).to_pydatetime()),
        model_name=model_name, model_version=model_version, in_domain=False, ood_reasons=[],
        expected_mae=None, prediction_interval=None, regime=None, notes=[reason],
        used_fallback=True, fallback_reason=fallback_reason, weather_source=WeatherSource.FORECAST)


def _weather_failure(site: _DayAheadSite, target_utc: pd.Timestamp, lead: int, model_version: str,
                     reason: str) -> PredictionResult:
    """Result recording a weather-provider failure (never raised out of predict_*)."""
    return _empty_result(site, target_utc, lead, model_version,
                         f"Forecast weather unavailable for {site.describe()}: {reason}. No prediction was made.",
                         FALLBACK_WEATHER_UNAVAILABLE)


def _weather_head(w: pd.Series, site: _DayAheadSite, target_utc: pd.Timestamp, lead: int, base: dict) -> list[str]:
    wall = site.site_clock(pd.Timestamp(w[CFG.TIME_COL]))
    return [f"Weather source: Open-Meteo FORECAST (hourly mean ending {w['interval_end_utc']} UTC, stamped at "
            f"its midpoint {wall} site time). Lead time {lead} min ({lead / 60:.1f} h) from issue to target "
            f"{site.site_clock(site.tau(target_utc))} (site time, UTC{site.ref_offset:+g}).",
            f"Gt = forecast GHI {float(w.get('ghi', np.nan)):.0f} W/m² transposed to the plane (tilt "
            f"{site.tilt:.0f}°, azimuth {site.azimuth:.0f}°) = {base['irradiance']:.0f} W/m²; module temperature ESTIMATED "
            f"({CFG.MODULE_TEMP_MODEL}) = {base['module_temp']:.1f} °C.",
            "Day-ahead accuracy is UNVALIDATED on historical data; the Tier 2 (ERA5 reanalysis) error is "
            "its lower bound."]


def _dayahead_core(w: pd.Series, site: _DayAheadSite, target_utc: pd.Timestamp, lead: int, name: str,
                   model, meta: dict, extra_notes: list[str], site_id: Optional[str] = None) -> PredictionResult:
    """Run a registered site's conditional model on one forecast-weather row (``w`` stamped in tau clock)."""
    base = {c: float(w[c]) for c in BASE_COLS}
    row = pd.DataFrame({**{k: [v] for k, v in base.items()}, CFG.TIME_COL: [pd.Timestamp(w[CFG.TIME_COL])]})
    fs = meta["feature_set"]
    X = conditional_features(row, fs, site=site.solar_kwargs() if fs != "env" else None)[meta["features"]]
    reasons, notes = detect_ood(X.iloc[0], base, meta)
    if site.other:
        reasons.append(OODReason.SITE_EXTRAPOLATION)
        notes.append(f"Location/geometry differs from the registered site ({site.describe()}): the model was "
                     "trained on one module at one site; climate, horizon and module behaviour elsewhere "
                     "are unvalidated.")
    raw = float(model.predict(X)[0])
    wall = site.site_clock(pd.Timestamp(w[CFG.TIME_COL]))
    head = _weather_head(w, site, target_utc, lead, base)
    if site_id:
        head.insert(0, f"Site: '{site_id}' (model trained on that site's own history).")
    inputs = FeatureVector(gt=base["irradiance"], temp_mid_avg=base["module_temp"], tamb=base["ambient_temp"], ws=base["wind_speed"],
                           timestamp=wall.to_pydatetime(),
                           extras={c: float(X.iloc[0][c]) for c in X.columns if c not in BASE_COLS})
    return _finish(raw, mode=PredictionMode.FORECAST, horizon=lead, inputs=inputs, meta=meta,
                   model_name=_site_label(name, site_id), gt_for_regime=base["irradiance"], reasons=reasons,
                   notes=head + extra_notes + notes, weather_source=WeatherSource.FORECAST)


def _physics_floor(rated_capacity_w: float) -> Optional[tuple[float, float]]:
    """No floor. An error measured at one site is never applied to another (Rule 3): a site without its own
    measured record has no error estimate, and the result says so."""
    return None


def _physics_core(w: pd.Series, site: _DayAheadSite, target_utc: pd.Timestamp, lead: int,
                  rated_capacity_w: Optional[float], temp_coefficient: float, extra_notes: list[str]
                  ) -> PredictionResult:
    """PHYSICS FALLBACK: no trained model is registered for the requested site."""
    from src.physics_model import PHYSICS_MODEL_NAME, predict_physics
    import pvlib
    if not rated_capacity_w:
        return _empty_result(site, target_utc, lead, pvlib.__version__,
                             f"No trained model is registered for {site.describe()}, and the physics fallback needs "
                             "the plant's rated capacity (rated_capacity_w), which was not supplied. No prediction "
                             "was made. Register and train a site model, or pass rated_capacity_w.",
                             FALLBACK_NO_SITE_MODEL, model_name=PHYSICS_MODEL_NAME)
    base = {c: float(w[c]) for c in BASE_COLS}
    wall = site.site_clock(pd.Timestamp(w[CFG.TIME_COL]))
    first = (f"PHYSICS MODEL (requested explicitly) for {site.describe()}: PVWatts with no training data, instead "
             "of any trained model." if getattr(site, "forced_physics", False) else
             f"PHYSICS FALLBACK: no trained model is registered for {site.describe()}, so the PVWatts physics "
             "model (no training data) is used instead of a trained model.")
    notes = [first] + _weather_head(w, site, target_utc, lead, base) + extra_notes
    return predict_physics(base["irradiance"], base["ambient_temp"], base["wind_speed"], wall.to_pydatetime(), site.lat, site.lon,
                           site.tilt, site.azimuth, rated_capacity_w, temp_coefficient, irradiance_is_poa=True,
                           utc_offset_hours=site.offset, altitude=site.altitude,
                           weather_source=WeatherSource.FORECAST,
                           mode=PredictionMode.FORECAST, horizon_minutes=lead,
                           error_floor=_physics_floor(rated_capacity_w), extra_notes=notes)


def _dayahead_setup(latitude, longitude, tilt, azimuth, provider, force_physics: bool = False):
    """Resolve the request to a registered site (its own model) or to the physics fallback (None)."""
    from src.registry import match_site, site_metadata
    from src.weather import ForecastProvider
    if None in (latitude, longitude, tilt, azimuth):
        raise ValueError("a day-ahead request needs latitude, longitude, tilt and azimuth: no site's geometry is assumed")
    lat, lon, tl, az = float(latitude), float(longitude), float(tilt), float(azimuth)
    name = timed_conditional_model()
    sid = None if force_physics else match_site(lat, lon, tl, az, model=name)
    site = _DayAheadSite(lat, lon, tl, az, site_metadata(sid) if sid else None)
    site.forced_physics = force_physics
    model, meta = _model(name, sid) if sid else (None, None)
    prov = provider or ForecastProvider(site.lat, site.lon, site.tilt, site.azimuth, utc_offset_hours=site.offset,
                                        altitude=site.altitude, site_id=sid)
    return site, sid, name, model, meta, prov


def _dayahead_row(w, site, sid, name, model, meta, target_utc, lead, extra, rated_capacity_w, temp_coefficient):
    if sid is None:
        return _physics_core(w, site, target_utc, lead, rated_capacity_w, temp_coefficient, extra)
    return _dayahead_core(w, site, target_utc, lead, name, model, meta, extra, site_id=sid)


def _version(meta: Optional[dict]) -> str:
    if meta:
        return meta["model_version"]
    import pvlib
    return pvlib.__version__


def predict_dayahead(target_datetime, latitude: Optional[float] = None, longitude: Optional[float] = None,
                     tilt: Optional[float] = None, azimuth: Optional[float] = None, *,
                     provider=None, now: Optional[datetime] = None, rated_capacity_w: Optional[float] = None,
                     temp_coefficient: float = CFG.PHYSICS_TEMP_COEFF, force_physics: bool = False) -> PredictionResult:
    """Day-ahead Pmax at ``target_datetime`` from FORECAST weather (Tier 3).

    ``target_datetime``: naive = site local standard time (UTC+5:30); tz-aware is converted.
    Location/geometry default to the inferred site. The request is resolved through the site
    registry: a registered site within ``CFG.SITE_MATCH_KM`` (tilt/azimuth within 5°) uses ITS OWN
    trained conditional model. With no registered site the **PVWatts physics model** is used
    instead — stated in ``notes`` and ``model_name="pvwatts_physics"``, never silently — which
    needs ``rated_capacity_w``; without it no prediction is made
    (``used_fallback=True, fallback_reason="no_model_for_site"``).

    Returns ``mode=FORECAST``, ``weather_source="forecast"``, ``horizon_minutes`` = lead time
    from now. ``expected_mae`` comes from the Tier 2 per-regime figures (trained model) or the
    physics validation floored at the Tier 2 worst band (physics), always with
    ``expected_mae_extrapolated=True``. Forecast Gt < 100 W/m² gives ``in_domain=False`` with
    ``GT_BELOW_DOMAIN`` and ``predicted_pmax=None``. A weather failure returns
    ``used_fallback=True``, ``fallback_reason="weather_unavailable"`` and ``predicted_pmax=None``.
    """
    from src.weather import WeatherUnavailable
    site, sid, name, model, meta, prov = _dayahead_setup(latitude, longitude, tilt, azimuth, provider, force_physics)
    target_utc = _to_utc(target_datetime, site.ref_offset)
    now_utc = _to_utc(now, site.ref_offset) if now is not None else pd.Timestamp.now(tz="UTC")
    lead = int(round((target_utc - now_utc).total_seconds() / 60))
    tau = site.tau(target_utc)
    try:
        w = prov.get(tau - pd.Timedelta(hours=1), tau + pd.Timedelta(hours=1))
    except WeatherUnavailable as exc:
        return _weather_failure(site, target_utc, lead, _version(meta), str(exc))
    rejected = _cleaning_reject(w, [target_utc.ceil("h")])
    if rejected:
        r = _empty_result(site, target_utc, lead, _version(meta),
                          f"{rejected['code']}: {rejected['reason']}. Nothing was predicted: the data this prediction "
                          "would rest on did not survive cleaning (a refetch may resolve it).", FALLBACK_INPUT_REJECTED)
        return dc_replace(r, cleaning={**w.attrs.get("cleaning", {}), "a8": rejected})
    gap = (w[CFG.TIME_COL] - tau).abs()
    if gap.min() > pd.Timedelta(minutes=30):
        return _weather_failure(site, target_utc, lead, _version(meta),
                                "no hourly forecast interval contains the target time")
    extra = [] if lead >= 0 else ["Target time is in the past: this is the forecast that was available, "
                                  "not a measurement."]
    row = w.loc[gap.idxmin()]
    res = _dayahead_row(row, site, sid, name, model, meta, target_utc, lead, extra, rated_capacity_w, temp_coefficient)
    if "cleaning" in w.attrs:
        res = dc_replace(res, cleaning={**w.attrs["cleaning"], "target_provenance": row.get("provenance"),
                                        "target_above_clear_sky_tolerance": bool(row.get("above_clear_sky_tolerance", False))})
    return res


def predict_day_profile(date, latitude: Optional[float] = None, longitude: Optional[float] = None,
                        tilt: Optional[float] = None, azimuth: Optional[float] = None, *,
                        provider=None, now: Optional[datetime] = None, rated_capacity_w: Optional[float] = None,
                        temp_coefficient: float = CFG.PHYSICS_TEMP_COEFF, force_physics: bool = False) -> pd.DataFrame:
    """Hourly day-ahead Pmax for every forecast hour of ``date`` (site local standard time).

    One row per forecast hour: time (site clock, hour-interval midpoint), weather inputs,
    predicted_pmax, in_domain, ood_reasons, expected_mae, interval, counted_in_energy.
    Site resolution and the physics fallback are as in :func:`predict_dayahead`
    (``attrs["model_name"]`` names the model used).

    The daily energy estimate travels WITH its exclusion statement in ``df.attrs["energy"]``:
    ``{"wh": ..., "excludes": energy_exclusion_note(meta), "hours_counted": ..., "hours_excluded": ...}``.
    Hours with a hard out-of-domain reason (forecast Gt < 100 W/m², or physically impossible
    input) are excluded and their predicted_pmax is NaN. If the forecast is unavailable the
    frame is empty and ``attrs["error"]`` says why.
    """
    from src.physics_model import PHYSICS_MODEL_NAME
    from src.weather import WeatherUnavailable
    site, sid, name, model, meta, prov = _dayahead_setup(latitude, longitude, tilt, azimuth, provider, force_physics)
    used = _site_label(name, sid) if sid else PHYSICS_MODEL_NAME
    day = pd.Timestamp(date).normalize()
    now_utc = _to_utc(now, site.ref_offset) if now is not None else pd.Timestamp.now(tz="UTC")
    start_utc, end_utc = _to_utc(day, site.ref_offset), _to_utc(day + pd.Timedelta(hours=23, minutes=59), site.ref_offset)
    cols = [CFG.TIME_COL, "irradiance", "ambient_temp", "wind_speed", "module_temp", "predicted_pmax", "in_domain", "ood_reasons",
            "expected_mae", "interval_low", "interval_high", "lead_minutes", "counted_in_energy"]
    try:
        w = prov.get(site.tau(start_utc), site.tau(end_utc))
    except WeatherUnavailable as exc:
        out = pd.DataFrame(columns=cols)
        out.attrs.update(error=str(exc), energy={"wh": None, "excludes": energy_exclusion_note(meta),
                                                 "hours_counted": 0, "hours_excluded": 0},
                         weather_source=WeatherSource.FORECAST.value, model_name=used)
        return out
    rejected = _cleaning_reject(w, None)
    if rejected:
        out = pd.DataFrame(columns=cols)
        out.attrs.update(error=f"{rejected['code']}: {rejected['reason']}", a8=rejected,
                         cleaning=w.attrs.get("cleaning"),
                         energy={"wh": None, "excludes": energy_exclusion_note(meta), "hours_counted": 0, "hours_excluded": 0},
                         weather_source=WeatherSource.FORECAST.value, model_name=used)
        return out
    if sid is None and not rated_capacity_w:
        out = pd.DataFrame(columns=cols)
        msg = (f"no trained model is registered for {site.describe()} and no rated_capacity_w was given for "
               "the physics fallback")
        out.attrs.update(error=msg, energy={"wh": None, "excludes": energy_exclusion_note(meta),
                                            "hours_counted": 0, "hours_excluded": 0},
                         weather_source=WeatherSource.FORECAST.value, model_name=used)
        return out
    rows = []
    for _, r in w.iterrows():
        tgt_utc = (pd.Timestamp(r[CFG.TIME_COL]) - pd.Timedelta(hours=site.offset)).tz_localize("UTC")
        lead = int(round((tgt_utc - now_utc).total_seconds() / 60))
        res = _dayahead_row(r, site, sid, name, model, meta, tgt_utc, lead, [], rated_capacity_w, temp_coefficient)
        hard = bool(set(res.ood_reasons) & HARD_OOD_REASONS)
        lo, hi = res.prediction_interval if res.prediction_interval else (None, None)
        rows.append({CFG.TIME_COL: res.inputs.timestamp, "irradiance": res.inputs.gt, "ambient_temp": res.inputs.tamb, "wind_speed": res.inputs.ws,
                     "module_temp": res.inputs.temp_mid_avg,
                     # hard out-of-domain hours (night, Gt < 100) carry no usable prediction
                     "predicted_pmax": float("nan") if res.predicted_pmax is None else res.predicted_pmax,
                     "in_domain": res.in_domain, "ood_reasons": "|".join(x.value for x in res.ood_reasons),
                     "expected_mae": res.expected_mae, "interval_low": lo, "interval_high": hi,
                     "lead_minutes": lead,
                     # the cleaning layer's metric gate (night + data-derived domain) as well as the hard OOD check
                     "counted_in_energy": (not hard) and bool(r.get("in_metrics", True))})
    out = pd.DataFrame(rows, columns=cols)
    counted = out["counted_in_energy"].astype(bool)
    energy = float(out.loc[counted, "predicted_pmax"].sum()) * 1.0     # hourly mean power x 1 h = Wh
    fallback = ((" PHYSICS MODEL (requested explicitly)" if force_physics else
                 " PHYSICS FALLBACK: no trained model is registered for this site") +
                f"; PVWatts with rated capacity {rated_capacity_w:g} W is used.") if sid is None else ""
    out.attrs.update(
        energy={"wh": energy, "excludes": energy_exclusion_note(meta), "hours_counted": int(counted.sum()),
                "hours_excluded": int((~counted).sum())},
        weather_source=WeatherSource.FORECAST.value, model_name=used, site=site.describe(), site_id=sid,
        note=("Hourly forecast means stamped at interval midpoints; Tier 2 (ERA5) error is a lower bound on "
              "this profile's error. Day-ahead accuracy is unvalidated on historical data." + fallback))
    return out


def format_energy(profile: pd.DataFrame) -> str:
    """The energy figure WITH its exclusion statement (the only sanctioned way to print it)."""
    e = profile.attrs.get("energy") or {}
    if e.get("wh") is None:
        return f"Daily energy: unavailable ({profile.attrs.get('error', 'no forecast')}). {e.get('excludes', '')}".strip()
    return (f"Estimated daily energy: {e['wh']:.0f} Wh over {e['hours_counted']} counted hours "
            f"({e['hours_excluded']} hours excluded). {e['excludes']}")


# --------------------------------------------------------------------------- gap-fill deliverable
def reconstruct_null_targets(site_id: str, path: Path = RECONSTRUCTED_CSV) -> pd.DataFrame:
    """Reconstruct Pmax for every null-target row and save it as a SEPARATE CSV.

    The clean dataset is not modified: its targets stay missing. Every row carries
    ``source = "model_reconstruction"``.

    Returns:
        The reconstruction table (also written to ``path``).
    """
    df = _clean_frame(site_id)
    null_ts = df.loc[df[CFG.TARGET].isna(), CFG.TIME_COL]
    rows = []
    for ts in null_ts:
        r = predict_historical(ts.to_pydatetime(), site_id)
        lo, hi = r.prediction_interval if r.prediction_interval else (None, None)
        rows.append({"timestamp": ts, "irradiance": r.inputs.gt, "module_temp": r.inputs.temp_mid_avg,
                     "ambient_temp": r.inputs.tamb, "wind_speed": r.inputs.ws, **r.inputs.extras,
                     "reconstructed_pmax": r.predicted_pmax, "interval_low": lo, "interval_high": hi,
                     "expected_mae": r.expected_mae, "in_domain": r.in_domain,
                     "ood_reasons": "|".join(x.value for x in r.ood_reasons), "in_sample_day": r.in_sample,
                     "model_name": r.model_name, "model_version": r.model_version,
                     "source": "model_reconstruction"})
    out = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log.info("Reconstructed %d null-target rows -> %s", len(out), path)
    return out


# --------------------------------------------------------------------------- cleaning records (src.cleaning)
from dataclasses import replace as dc_replace  # noqa: E402
def _attach_conditional_record(res: PredictionResult) -> PredictionResult:
    """A what-if prediction rests on one supplied set of inputs. A physically impossible one is A1 (a requested
    input outside the physical domain), recorded here as quarantined by the physical rule."""
    from src.cleaning.provenance import Provenance
    from src.cleaning.stage import point_record
    bad = OODReason.PHYSICALLY_INCONSISTENT in res.ood_reasons
    return dc_replace(res, cleaning=point_record(
        provenance=Provenance.MEASURED, hours_requested=1, hours_clean=0 if bad else 1,
        quarantined={"physically_inconsistent (requested input: A1)": 1} if bad else {},
        note="supplied values of the kind an on-site instrument measures"))


def _attach_forecast_record(res: PredictionResult, history_df: pd.DataFrame, horizon_minutes: int) -> PredictionResult:
    """A short-horizon forecast rests on the lag window [t - MAX_LOOKBACK, t] of the cleaned record."""
    from src.cleaning.provenance import Provenance
    from src.cleaning.stage import point_record
    from src.features import MAX_LOOKBACK_MIN
    if history_df is None or history_df.empty:
        return res
    h = history_df.sort_values(CFG.TIME_COL)
    t = pd.Timestamp(h[CFG.TIME_COL].iloc[-1])
    win = h[h[CFG.TIME_COL] >= t - pd.Timedelta(minutes=MAX_LOOKBACK_MIN)]
    expected = MAX_LOOKBACK_MIN // CFG.SAMPLING_MINUTES + 1
    ok = win["is_trainable"].astype(bool) if "is_trainable" in win else pd.Series(True, index=win.index)
    flags = win.get("quality_flag", pd.Series("", index=win.index))
    q = {}
    for f in flags[~ok]:
        for rule in (str(f).split("|") if f else ["flagged"]):
            q[rule] = q.get(rule, 0) + 1
    return dc_replace(res, cleaning=point_record(
        provenance=Provenance.MEASURED, hours_requested=expected, hours_clean=int(ok.sum()), quarantined=q,
        note=f"{expected} ten-minute samples of the cleaned 2010 record (the lag window); the unit is samples, not hours"))


_predict_conditional_core, _predict_forecast_core = predict_conditional, predict_forecast


def predict_conditional(*args, **kwargs) -> PredictionResult:  # noqa: F811
    return _attach_conditional_record(_predict_conditional_core(*args, **kwargs))


def predict_forecast(history_df: pd.DataFrame, horizon_minutes: int, site_id: str = None) -> PredictionResult:  # noqa: F811
    return _attach_forecast_record(_predict_forecast_core(history_df, horizon_minutes, site_id=site_id), history_df,
                                   horizon_minutes)


predict_conditional.__doc__ = _predict_conditional_core.__doc__
predict_forecast.__doc__ = _predict_forecast_core.__doc__
