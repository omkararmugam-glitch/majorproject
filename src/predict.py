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
    outside the physical plausibility bounds ``CFG.bounds_by_column()`` — e.g.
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
  3. Any hard reason: ``expected_mae = None``, ``prediction_interval = None``,
     ``expected_mae_extrapolated = False`` — no figure exists and none is borrowed.

Conventions:
  * ``ood_reasons == [OODReason.NONE]`` when in domain.
  * ``used_fallback`` / ``fallback_reason``: True / "insufficient_history" when a
    forecast could not apply the trained model and returned persistence.
  * HISTORICAL only: ``in_sample`` (True if the day was used for training),
    ``measured_actual_available`` and ``observed_pmax``.
  * Predictions are clipped to ``CFG.PMAX_BOUNDS``; clipping is noted.
  * ``regime``: "low_irradiance" (< 300), "mid" (300–600), "high_irradiance" (≥ 600 W/m²).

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
from src.contracts import HARD_OOD_REASONS, FeatureVector, OODReason, PredictionMode, PredictionResult
from src.evaluate import gt_regime_label
from src.features import conditional_features, forecast_features
from src.models import load_model
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

BASE_COLS = ("Gt", "Temp_Mid_avg", "Tamb", "WS")
RECONSTRUCTED_CSV = CFG.CLEAN_PARQUET.parent / "reconstructed_pmax.csv"
FALLBACK_INSUFFICIENT_HISTORY = "insufficient_history"


# --------------------------------------------------------------------------- caching
@lru_cache(maxsize=None)
def _model(name: str) -> tuple[Any, dict]:
    """Load a persisted model + sidecar once per process."""
    log.info("Loading model %s", name)
    return load_model(name)


@lru_cache(maxsize=1)
def _clean_frame() -> pd.DataFrame:
    """The cleaned dataset (for HISTORICAL mode), loaded once."""
    from src.clean import load_clean
    return load_clean()


@lru_cache(maxsize=1)
def _test_days() -> frozenset:
    """Calendar days held out from training (identical split to models.train_and_compare)."""
    from src.splits import holdout_days
    df = _clean_frame()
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


_RANGE_REASON = {"Gt": OODReason.GT_ABOVE_RANGE, "gt_lag": OODReason.GT_ABOVE_RANGE,
                 "gt_mean": OODReason.GT_ABOVE_RANGE, "Temp_Mid_avg": OODReason.TEMP_OUT_OF_RANGE,
                 "Tamb": OODReason.TEMP_OUT_OF_RANGE, "WS": OODReason.WS_OUT_OF_RANGE}


def _reason_for(feature: str) -> Optional[OODReason]:
    for prefix, reason in _RANGE_REASON.items():
        if feature == prefix or (prefix.endswith(("lag", "mean")) and feature.startswith(prefix)):
            return reason
    return None


def physical_inconsistencies(gt: float, temp_mid_avg: float, tamb: float, ws: float) -> list[str]:
    """Return descriptions of physically impossible aspects of the input (empty if none).

    Uses the same physical plausibility bounds as cleaning (``CFG.bounds_by_column``),
    plus: a sunlit module cannot be colder than the air at Gt ≥ ``PHYS_INVERSION_MIN_GT``.
    Gt below the domain floor is handled separately (``GT_BELOW_DOMAIN``).
    """
    out: list[str] = []
    vals = {"Gt": gt, "Temp_Mid_avg": temp_mid_avg, "Tamb": tamb, "WS": ws}
    for col, v in vals.items():
        lo, hi = CFG.bounds_by_column()[col]
        if not np.isfinite(v):
            out.append(f"{col} is not a finite number.")
        elif col == "Gt" and v < lo:
            out.append(f"Gt = {v:g} W/m² is negative.")
        elif (col != "Gt" and v < lo) or v > hi:
            out.append(f"{col} = {v:g} is outside the physical plausibility bounds [{lo:g}, {hi:g}] "
                       "used by cleaning.")
    if np.isfinite(gt) and gt >= CFG.PHYS_INVERSION_MIN_GT and temp_mid_avg < tamb:
        out.append(f"Module temperature {temp_mid_avg:g} °C is below ambient {tamb:g} °C at Gt = {gt:g} W/m²: "
                   "a sunlit module cannot be colder than the air (no trainable row shows this at "
                   f"Gt ≥ {CFG.PHYS_INVERSION_MIN_GT:g}).")
    return out


def detect_ood(x: pd.Series, base: dict[str, float], meta: dict) -> tuple[list[OODReason], list[str]]:
    """Run the domain, physical-consistency, per-feature range and multivariate checks.

    ``base`` holds the raw environmental inputs (Gt, Temp_Mid_avg, Tamb, WS) at
    the prediction (or forecast-origin) time.

    Returns:
        ``(reasons, notes)``; reasons is empty when in domain.
    """
    reasons: list[OODReason] = []
    notes: list[str] = []
    gt = base["Gt"]
    if not np.isfinite(gt) or gt < CFG.GT_DOMAIN_MIN:
        reasons.append(OODReason.GT_BELOW_DOMAIN)
        notes.append(f"Gt = {gt:g} W/m² is below the validity domain (Gt ≥ {CFG.GT_DOMAIN_MIN:g}); "
                     "the training data contains no such conditions.")
    phys = physical_inconsistencies(gt, base["Temp_Mid_avg"], base["Tamb"], base["WS"])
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
    lo, hi = CFG.PMAX_BOUNDS
    note = (f"{100 * (1 - meta['conformal']['alpha']):.0f}% split-conformal interval and CV MAE for Gt regime "
            f"'{fine}' (half-width {half:.2f} W).")
    return float(mae), (max(lo, pred - half), min(hi, pred + half)), [note]


def _finish(raw_pred: float, *, mode: PredictionMode, horizon: int, inputs: FeatureVector, meta: dict,
            model_name: str, gt_for_regime: float, reasons: list[OODReason], notes: list[str]
            ) -> PredictionResult:
    """Clip, attach the three-state reliability fields and build the frozen result."""
    lo, hi = CFG.PMAX_BOUNDS
    pred = float(np.clip(raw_pred, lo, hi)) if np.isfinite(raw_pred) else float("nan")
    if np.isfinite(raw_pred) and pred != raw_pred:
        notes.append(f"Raw model output {raw_pred:.2f} W clipped to physical bounds [{lo:g}, {hi:g}] W.")
    head = [f"Model {meta['model_name']} ({meta['task_family']}, {meta.get('feature_set')}), "
            f"selected by {meta.get('selection_rule')}."]
    extrapolated = False
    if set(reasons) & HARD_OOD_REASONS:
        exp_mae, interval = None, None
        notes.append("Hard out-of-domain: expected_mae and prediction_interval are None — the input is outside "
                     "the validity domain or physically impossible, so no error estimate exists.")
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
        feature_contributions=None, notes=head + notes, expected_mae_extrapolated=extrapolated)


# --------------------------------------------------------------------------- public API
def predict_conditional(gt: float, temp_mid_avg: float, tamb: float, ws: float,
                        timestamp: Optional[datetime] = None) -> PredictionResult:
    """Predict Pmax from environmental inputs (Task A, what-if).

    With ``timestamp`` the time-aware model (``conditional_env_time``) is used,
    without it the environment-only model (``conditional_env``). Never raises on
    out-of-domain values.

    Returns:
        ``PredictionResult`` with ``mode=CONDITIONAL`` and ``horizon_minutes=0``.
    """
    fs = "env_time" if timestamp is not None else "env"
    name = f"conditional_{fs}"
    model, meta = _model(name)
    base = {"Gt": float(gt), "Temp_Mid_avg": float(temp_mid_avg), "Tamb": float(tamb), "WS": float(ws)}
    row = pd.DataFrame({**{k: [v] for k, v in base.items()},
                        CFG.TIME_COL: [pd.Timestamp(timestamp) if timestamp else pd.NaT]})
    X = conditional_features(row, fs)[meta["features"]]          # same code path as training
    reasons, notes = detect_ood(X.iloc[0], base, meta)
    raw = float(model.predict(X)[0])
    if timestamp is None:
        notes.append("No timestamp supplied: environment-only model used (no time-of-day/season features).")
    inputs = FeatureVector(gt=base["Gt"], temp_mid_avg=base["Temp_Mid_avg"], tamb=base["Tamb"], ws=base["WS"],
                           timestamp=timestamp,
                           extras={c: float(X.iloc[0][c]) for c in X.columns if c not in BASE_COLS})
    return _finish(raw, mode=PredictionMode.CONDITIONAL, horizon=0, inputs=inputs, meta=meta,
                   model_name=name, gt_for_regime=base["Gt"], reasons=reasons, notes=notes)


def predict_forecast(history_df: pd.DataFrame, horizon_minutes: int) -> PredictionResult:
    """Predict ``Pmax(t + horizon)`` from history up to t = the last timestamp of ``history_df``.

    ``history_df`` needs columns time, Gt, Pmax, Temp_Mid_avg, Tamb, WS (and
    optionally is_trainable). If the 50-minute lag window before t is incomplete,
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
    name = f"forecast_h{horizon_minutes}"
    model, meta = _model(name)
    hist = history_df.sort_values(CFG.TIME_COL).reset_index(drop=True)
    has_flags = "is_trainable" in hist
    X_all, valid = forecast_features(hist, horizon_minutes, require_trainable_history=has_flags)
    last = hist.index[-1]
    x, origin = X_all.loc[last], hist.loc[last]
    base = {c: float(origin[c]) for c in BASE_COLS}
    target_time = origin[CFG.TIME_COL] + pd.Timedelta(minutes=horizon_minutes)
    notes = [f"Forecast origin t = {origin[CFG.TIME_COL]}, target t+h = {target_time}."]
    if not has_flags:
        notes.append("history_df has no is_trainable column: lag rows were not quality-checked.")
    inputs = FeatureVector(gt=base["Gt"], temp_mid_avg=base["Temp_Mid_avg"], tamb=base["Tamb"], ws=base["WS"],
                           timestamp=origin[CFG.TIME_COL].to_pydatetime(),
                           extras={c: float(x[c]) for c in X_all.columns if c not in BASE_COLS})

    if not bool(valid.loc[last]):
        missing = [c for c in X_all.columns if not np.isfinite(x[c])]
        fine = gt_regime_label([base["Gt"]]).iloc[0]
        p_mae = _persistence_by_regime(horizon_minutes).get(fine)
        notes.insert(0, "Trained forecaster not applied: the lag window [t-50 min, t] is incomplete, crosses "
                        "midnight or contains a flagged row; plain persistence Pmax(t) returned. "
                        f"Unavailable features: {missing or 'flagged rows in window'}."
                        + (f" For reference, persistence's held-out test MAE in Gt regime '{fine}' at this "
                           f"horizon was {p_mae:.2f} W." if p_mae is not None else ""))
        raw = float(origin[CFG.TARGET]) if pd.notna(origin[CFG.TARGET]) else float("nan")
        if not np.isfinite(raw):
            notes.insert(1, "Pmax(t) is also missing: no forecast can be produced (predicted_pmax is NaN).")
        reasons = []
        if not base["Gt"] >= CFG.GT_DOMAIN_MIN:
            reasons.append(OODReason.GT_BELOW_DOMAIN)
        if physical_inconsistencies(gt=base["Gt"], temp_mid_avg=base["Temp_Mid_avg"], tamb=base["Tamb"],
                                    ws=base["WS"]):
            reasons.append(OODReason.PHYSICALLY_INCONSISTENT)
        lo, hi = CFG.PMAX_BOUNDS
        return PredictionResult(
            predicted_pmax=float(np.clip(raw, lo, hi)) if np.isfinite(raw) else raw,
            mode=PredictionMode.FORECAST, horizon_minutes=horizon_minutes, inputs=inputs,
            model_name="persistence", model_version=meta["model_version"], in_domain=False,
            ood_reasons=reasons, expected_mae=None, prediction_interval=None,
            regime=result_regime(base["Gt"]), feature_contributions=None, notes=notes,
            used_fallback=True, fallback_reason=FALLBACK_INSUFFICIENT_HISTORY)

    X = X_all.loc[[last], meta["features"]]
    reasons, ood_notes = detect_ood(X.iloc[0], base, meta)
    notes += ood_notes
    notes.append("Gt at the target time is unknown and NOT used; the model trained only on targets with "
                 "Gt ≥ 100 W/m², so a target falling at dusk/dawn is outside what it has seen.")
    raw = float(model.predict(X)[0])
    return _finish(raw, mode=PredictionMode.FORECAST, horizon=horizon_minutes, inputs=inputs, meta=meta,
                   model_name=name, gt_for_regime=base["Gt"], reasons=reasons, notes=notes)


def predict_historical(timestamp: datetime) -> PredictionResult:
    """Reconstruct the conditional (time-aware) prediction for a timestamp present in the dataset.

    Structured fields: ``in_sample`` (the day was used for training),
    ``measured_actual_available`` and ``observed_pmax``. A reconstruction for a row
    with no measurement must never be presented as a measurement.

    Raises:
        LookupError: the timestamp is not in the dataset (no inputs exist for it).
    """
    df = _clean_frame()
    ts = pd.Timestamp(timestamp)
    hit = df.loc[df[CFG.TIME_COL] == ts]
    if hit.empty:
        raise LookupError(f"{ts} is not in the dataset (10-min daylight samples with Gt ≥ 100 only)")
    r = hit.iloc[0]
    base = predict_conditional(float(r["Gt"]), float(r["Temp_Mid_avg"]), float(r["Tamb"]), float(r["WS"]),
                               timestamp=ts.to_pydatetime())
    notes = list(base.notes)
    actual = r[CFG.TARGET]
    has_actual = bool(pd.notna(actual))
    if has_actual:
        notes.append(f"Observed Pmax = {actual:.0f} W; prediction error = {base.predicted_pmax - actual:+.2f} W.")
    else:
        notes.append("No measured Pmax exists for this timestamp (I-V tracer outage): the value is a model "
                     "reconstruction, not a measurement.")
    if r["quality_flag"]:
        notes.append(f"Row quality_flag = '{r['quality_flag']}': excluded from training and evaluation.")
    in_sample = ts.normalize() not in _test_days()
    notes.append("Training day: comparison is in-sample and optimistic." if in_sample
                 else "Held-out day: comparison is out-of-sample.")
    return replace(base, mode=PredictionMode.HISTORICAL, notes=notes, in_sample=in_sample,
                   measured_actual_available=has_actual,
                   observed_pmax=float(actual) if has_actual else None)


# --------------------------------------------------------------------------- gap-fill deliverable
def reconstruct_null_targets(path: Path = RECONSTRUCTED_CSV) -> pd.DataFrame:
    """Reconstruct Pmax for every null-target row and save it as a SEPARATE CSV.

    The clean dataset is not modified: its targets stay missing. Every row carries
    ``source = "model_reconstruction"``.

    Returns:
        The reconstruction table (also written to ``path``).
    """
    df = _clean_frame()
    null_ts = df.loc[df[CFG.TARGET].isna(), CFG.TIME_COL]
    rows = []
    for ts in null_ts:
        r = predict_historical(ts.to_pydatetime())
        lo, hi = r.prediction_interval if r.prediction_interval else (None, None)
        rows.append({"timestamp": ts, "Gt": r.inputs.gt, "Temp_Mid_avg": r.inputs.temp_mid_avg,
                     "Tamb": r.inputs.tamb, "WS": r.inputs.ws, **r.inputs.extras,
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
