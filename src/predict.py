"""Section 13 — Part B's ONLY entry point into Part A.

Every function returns a frozen ``PredictionResult``. Out-of-domain inputs never
raise: the prediction is returned with ``in_domain=False`` and the reasons, and
Part B decides whether to abstain. Part A reports facts.

Conventions (stable, documented for Part B):
  * ``ood_reasons == [OODReason.NONE]`` when the input is in domain.
  * ``expected_mae`` = out-of-fold CV MAE of the persisted model in the input's
    irradiance regime (not the global MAE). Below 100 W/m^2 no validation data
    exists; the WORST regime's MAE is reported and a note says so.
  * ``prediction_interval`` = split-conformal 90% interval for that regime.
  * Predictions are clipped to ``CFG.PMAX_BOUNDS``; clipping is noted.
  * ``regime``: "low_irradiance" (< 300), "mid" (300-600), "high_irradiance" (>= 600 W/m^2).

Only API misuse raises: an untrained forecast horizon, an empty history frame, or
a historical timestamp that is not in the dataset.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.contracts import FeatureVector, OODReason, PredictionMode, PredictionResult
from src.evaluate import gt_regime_label
from src.features import conditional_features, forecast_features
from src.models import load_model
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

BASE_COLS = ("Gt", "Temp_Mid_avg", "Tamb", "WS")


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
    """Persistence baseline's held-out test metrics per stratum (from the Task B results file)."""
    from src.models import RESULTS_DIR
    from src.utils.io import load_json
    s = load_json(RESULTS_DIR / f"forecast_h{horizon}.json")
    r = next(r for r in s["runs"] if r["name"] == "persistence")["result"]
    return {"global": r["mae"], **{k.split(":", 1)[1]: v["mae"] for k, v in r["by_regime"].items()
                                   if k.startswith("gt:")}}


def _persistence_mae(horizon: int, gt: float) -> tuple[float, str]:
    """Persistence MAE for this Gt regime (worst regime if the regime was never observed)."""
    by = _persistence_by_regime(horizon)
    fine = gt_regime_label([gt]).iloc[0]
    if fine in by:
        return float(by[fine]), fine
    worst = max((k for k in by if k != "global"), key=by.get)
    return float(by[worst]), worst


# --------------------------------------------------------------------------- reliability helpers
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


def detect_ood(x: pd.Series, gt: float, meta: dict) -> tuple[list[OODReason], list[str]]:
    """Run the domain, per-feature range and Mahalanobis checks.

    Returns:
        ``(reasons, notes)``; reasons is empty when in domain.
    """
    reasons: list[OODReason] = []
    notes: list[str] = []
    if not np.isfinite(gt) or gt < CFG.GT_DOMAIN_MIN:
        reasons.append(OODReason.GT_BELOW_DOMAIN)
        notes.append(f"Gt = {gt:g} W/m² is below the validity domain (Gt ≥ {CFG.GT_DOMAIN_MIN:g}); "
                     "the training data contains no such conditions — the number is an extrapolation.")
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
            reasons.append(OODReason.MULTIVARIATE)
            notes.append(f"Mahalanobis distance {d:.2f} of ({', '.join(m['features'])}) exceeds the "
                         f"training {100 * m['quantile']:g}th percentile {m['threshold']:.2f}: this "
                         "combination of conditions is unusual even if each value is in range.")
    return reasons, notes


def _reliability(gt: float, pred: float, meta: dict) -> tuple[float, Optional[tuple], str, list[str]]:
    """expected_mae, prediction_interval, fine regime label and notes for this input's Gt regime."""
    notes: list[str] = []
    fine = gt_regime_label([gt]).iloc[0]
    by_reg = {k: v for k, v in meta["validation_mae_by_regime"].items() if k != "global"}
    halves = {k: v for k, v in meta["conformal"]["half_width_by_regime"].items() if k != "global"}
    if fine in by_reg:
        mae, half = by_reg[fine], halves.get(fine, meta["conformal"]["half_width_by_regime"]["global"])
    else:
        worst = max(by_reg, key=by_reg.get)
        mae, half = by_reg[worst], max(halves.values())
        notes.append(f"No validation data for Gt regime '{fine}'; expected_mae and interval use the worst "
                     f"validated regime ('{worst}') and are NOT calibrated for this input.")
    lo, hi = CFG.PMAX_BOUNDS
    interval = (max(lo, pred - half), min(hi, pred + half))
    notes.append(f"{100 * (1 - meta['conformal']['alpha']):.0f}% split-conformal interval for Gt regime "
                 f"'{fine}' (half-width {half:.2f} W).")
    return float(mae), interval, fine, notes


def _finish(raw_pred: float, *, mode: PredictionMode, horizon: int, inputs: FeatureVector, meta: dict,
            model_name: str, gt_for_regime: float, reasons: list[OODReason], notes: list[str]
            ) -> PredictionResult:
    """Clip, attach reliability fields and build the frozen result."""
    lo, hi = CFG.PMAX_BOUNDS
    pred = float(np.clip(raw_pred, lo, hi)) if np.isfinite(raw_pred) else float("nan")
    if np.isfinite(raw_pred) and pred != raw_pred:
        notes.append(f"Raw model output {raw_pred:.2f} W clipped to physical bounds [{lo:g}, {hi:g}] W.")
    exp_mae, interval, fine, rel_notes = _reliability(gt_for_regime, pred, meta)
    notes = [f"Model {meta['model_name']} ({meta['task_family']}, {meta.get('feature_set')}), "
             f"selected by {meta.get('selection_rule')}."] + notes + rel_notes
    return PredictionResult(
        predicted_pmax=pred, mode=mode, horizon_minutes=horizon, inputs=inputs,
        model_name=model_name, model_version=meta["model_version"],
        in_domain=not reasons, ood_reasons=list(reasons) or [OODReason.NONE],
        expected_mae=exp_mae, prediction_interval=interval, regime=result_regime(gt_for_regime),
        feature_contributions=None, notes=notes)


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
    row = pd.DataFrame({"Gt": [float(gt)], "Temp_Mid_avg": [float(temp_mid_avg)], "Tamb": [float(tamb)],
                        "WS": [float(ws)], CFG.TIME_COL: [pd.Timestamp(timestamp) if timestamp else pd.NaT]})
    X = conditional_features(row, fs)[meta["features"]]          # same code path as training
    reasons, notes = detect_ood(X.iloc[0], float(gt), meta)
    raw = float(model.predict(X)[0])
    if timestamp is None:
        notes.append("No timestamp supplied: environment-only model used (no time-of-day/season features).")
    inputs = FeatureVector(gt=float(gt), temp_mid_avg=float(temp_mid_avg), tamb=float(tamb), ws=float(ws),
                           timestamp=timestamp,
                           extras={c: float(X.iloc[0][c]) for c in X.columns if c not in BASE_COLS})
    return _finish(raw, mode=PredictionMode.CONDITIONAL, horizon=0, inputs=inputs, meta=meta,
                   model_name=name, gt_for_regime=float(gt), reasons=reasons, notes=notes)


def predict_forecast(history_df: pd.DataFrame, horizon_minutes: int) -> PredictionResult:
    """Predict ``Pmax(t + horizon)`` from history up to t = the last timestamp of ``history_df``.

    ``history_df`` needs columns time, Gt, Pmax, Temp_Mid_avg, Tamb, WS (and
    optionally is_trainable). If the 50-minute lag window before t is incomplete,
    crosses midnight or touches a flagged row, the model cannot be applied: the
    persistence baseline ``Pmax(t)`` is returned with ``in_domain=False``,
    ``model_name="persistence"``, ``ood_reasons`` holding only enum reasons that
    apply (possibly empty) and ``notes[0]`` starting ``INSUFFICIENT_HISTORY``.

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
    gt0 = float(origin["Gt"])
    target_time = origin[CFG.TIME_COL] + pd.Timedelta(minutes=horizon_minutes)
    notes = [f"Forecast origin t = {origin[CFG.TIME_COL]}, target t+h = {target_time}."]
    if not has_flags:
        notes.append("history_df has no is_trainable column: lag rows were not quality-checked.")
    inputs = FeatureVector(gt=gt0, temp_mid_avg=float(origin["Temp_Mid_avg"]), tamb=float(origin["Tamb"]),
                           ws=float(origin["WS"]), timestamp=origin[CFG.TIME_COL].to_pydatetime(),
                           extras={c: float(x[c]) for c in X_all.columns if c not in BASE_COLS})

    if not bool(valid.loc[last]):
        missing = [c for c in X_all.columns if not np.isfinite(x[c])]
        p_mae, fine = _persistence_mae(horizon_minutes, gt0)
        notes.insert(0, "INSUFFICIENT_HISTORY: the lag window [t-50 min, t] is incomplete, crosses midnight "
                        "or contains a flagged row, so the trained forecaster cannot be applied. Returned the "
                        "persistence baseline Pmax(t) instead. expected_mae is persistence's held-out test MAE "
                        f"in Gt regime '{fine}'; no calibrated interval exists for this fallback. "
                        f"Unavailable features: {missing or 'flagged rows in window'}.")
        raw = float(origin[CFG.TARGET]) if pd.notna(origin[CFG.TARGET]) else float("nan")
        if not np.isfinite(raw):
            notes.insert(1, "Pmax(t) is also missing: no forecast can be produced (predicted_pmax is NaN).")
        lo, hi = CFG.PMAX_BOUNDS
        reasons = [OODReason.GT_BELOW_DOMAIN] if not np.isfinite(gt0) or gt0 < CFG.GT_DOMAIN_MIN else []
        return PredictionResult(
            predicted_pmax=float(np.clip(raw, lo, hi)) if np.isfinite(raw) else raw,
            mode=PredictionMode.FORECAST, horizon_minutes=horizon_minutes, inputs=inputs,
            model_name="persistence", model_version=meta["model_version"], in_domain=False,
            ood_reasons=reasons, expected_mae=p_mae, prediction_interval=None, regime=result_regime(gt0),
            feature_contributions=None, notes=notes)

    X = X_all.loc[[last], meta["features"]]
    reasons, ood_notes = detect_ood(X.iloc[0], gt0, meta)
    notes += ood_notes
    notes.append("Gt at the target time is unknown and NOT used; the model trained only on targets with "
                 "Gt ≥ 100 W/m², so a target falling at dusk/dawn is outside what it has seen.")
    raw = float(model.predict(X)[0])
    return _finish(raw, mode=PredictionMode.FORECAST, horizon=horizon_minutes, inputs=inputs, meta=meta,
                   model_name=name, gt_for_regime=gt0, reasons=reasons, notes=notes)


def predict_historical(timestamp: datetime) -> PredictionResult:
    """Reconstruct the conditional (time-aware) prediction for a timestamp present in the dataset.

    The observed Pmax and the row's quality flag are reported in ``notes``. If the
    timestamp lies on a training day, the prediction is in-sample and a note says so.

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
    if pd.notna(actual):
        notes.append(f"Observed Pmax = {actual:.0f} W; prediction error = {base.predicted_pmax - actual:+.2f} W.")
    else:
        notes.append("Observed Pmax is missing (instrument outage, flag null_target); nothing to compare.")
    if r["quality_flag"]:
        notes.append(f"Row quality_flag = '{r['quality_flag']}': excluded from training and evaluation.")
    if ts.normalize() in _test_days():
        notes.append("This day was held out of training: the comparison is out-of-sample.")
    else:
        notes.append("This day was part of the training data: the comparison is IN-SAMPLE and "
                     "optimistic; expected_mae (from cross-validation) is the honest error estimate.")
    return replace(base, mode=PredictionMode.HISTORICAL, notes=notes)
