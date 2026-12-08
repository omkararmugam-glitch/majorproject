"""The interval in force for one prediction, at run time (prediction v2, branch only).

For the selected PV performance model (``conditional_env_time_physics``) with a timestamp: the context-aware
interval that passed its pre-registered acceptance test (artifacts/prediction_v2/final_test.json), the RBF
effective sample size behind it, and the measured conditional coverage of that interval in the query's hour on
the dev calibration surface (selection.json; never the test table).

Any other prediction (no timestamp, another model): the model's own split interval, ESS not computable ("context
unavailable"), and the coverage of the split interval in the query's Gt regime (deviation D2).

Returns ``None`` when there is no number (hard out-of-domain) or the v2 artifacts are absent; callers then keep the
existing behaviour.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any, Optional

from src.config import CFG, PROJECT_ROOT

PERFORMANCE_MODEL_V2 = "conditional_env_time_physics"
V2 = PROJECT_ROOT / "artifacts" / "prediction_v2"


@lru_cache(maxsize=1)
def _state() -> Optional[dict]:
    try:
        import pandas as pd

        from src.conformal_context import ContextConformal
        sel = json.loads((V2 / "selection.json").read_text(encoding="utf-8"))["models"]["performance"]
        final = json.loads((V2 / "final_test.json").read_text(encoding="utf-8"))["tasks"]["performance"]
        cal = pd.read_parquet(V2 / "calibration_performance.parquet")
    except (OSError, KeyError, ValueError):
        return None
    te = sel["track_e"]
    cand = te["candidates"][te["selected_candidate"]]
    in_force = bool(final["coverage"]["acceptance"]["context_aware_stays"])
    cc = ContextConformal(cand["scheme"], cand["param"], te["a7_rbf_bandwidth"]).fit(cal, cal["res"].to_numpy())
    surf = sel["dev_calibration_surface"]
    return {"cc": cc, "in_force": in_force, "scheme": te["selected_candidate"] if in_force else "split",
            "hour": {r["hour"]: r for r in surf["candidate" if in_force else "split"]["hour"]},
            "gt_regime": {r["gt_regime"]: r for r in surf["split"]["gt_regime"]}}


def _cell(row: Optional[dict], by: str, key, basis: str) -> dict:
    """``basis``: "measured" = an out-of-fold stratified cell the interval was NOT calibrated on (hour cell of the
    context-aware interval); "by_construction" = the split interval's own Mondrian stratum (Gt regime), whose
    coverage is the nominal level by construction, so it is not a measurement (closeout item 7)."""
    if not row:
        return {"by": by, "cell": key, "picp": None, "n": 0, "status": "no calibration points", "basis": basis}
    return {"by": by, "cell": key, "picp": row.get("picp"), "n": row.get("n_eval"), "status": row.get("status"),
            "basis": basis, "surface": "dev calibration surface (artifacts/prediction_v2/selection.json)"}


def annotate(result: Any) -> Optional[dict]:
    """The ``_interval`` payload for one PredictionResult (JSON-safe; an infinite half-width is ``finite: False``)."""
    if result.predicted_pmax is None:
        return None
    from src.conformal_context import context_frame, ess_threshold
    from src.evaluate import gt_regime_label
    pred, gt, ts = float(result.predicted_pmax), float(result.inputs.gt), result.inputs.timestamp
    level, thr = 1 - CFG.CONFORMAL_ALPHA, ess_threshold(CFG.CONFORMAL_ALPHA)
    split_ess = _split_ess(result, gt)
    if split_ess is not None and not result.prediction_interval:
        # the model's own split interval does not exist in this regime: its effective sample (the regime's clean
        # calibration count) is below (1 - alpha) / alpha, and the existing A7 rule reads exactly that
        reg = str(gt_regime_label([gt]).iloc[0])
        return {"point": pred, "half_width": None, "finite": False, "level": level, "scheme": "split",
                "ess": float(split_ess), "ess_threshold": thr, "context_available": False,
                "coverage_cell": _cell(None, "gt_regime", reg, "by_construction")}
    s = _state()
    if s is None and split_ess is None:
        return None
    if s is not None and str(result.model_name).split("@")[0] == PERFORMANCE_MODEL_V2 and ts is not None:
        import pandas as pd

        from src.registry import site_geometry
        from src.solar import solar_features
        geom = site_geometry(str(result.model_name).split("@")[-1])     # the model's own site
        t = pd.Timestamp(ts)
        csi = float(solar_features([t], gt=[gt], **geom)["clearsky_index"].iloc[0])
        ctx = context_frame([t], [csi], [pred], geom)
        ess = float(s["cc"].ess(ctx)[0])
        if s["in_force"]:
            hw = float(s["cc"].halfwidth(ctx)[0])
        else:
            lo, hi = result.prediction_interval
            hw = (hi - lo) / 2
        return {"point": pred, "half_width": hw if math.isfinite(hw) else None, "finite": math.isfinite(hw),
                "level": level, "scheme": s["scheme"], "ess": ess, "ess_threshold": thr, "context_available": True,
                "coverage_cell": _cell(s["hour"].get(t.hour), "hour", t.hour,
                                      "measured" if s["in_force"] else "measured_split_hour")}
    if not result.prediction_interval:
        return None
    lo, hi = result.prediction_interval
    reg = str(gt_regime_label([gt]).iloc[0])
    return {"point": pred, "half_width": (hi - lo) / 2, "finite": True, "level": level, "scheme": "split",
            "ess": None if split_ess is None else float(split_ess), "ess_threshold": thr, "context_available": False,
            "coverage_cell": _cell(s["gt_regime"].get(reg) if s is not None else None, "gt_regime", reg,
                                   "by_construction")}


def _split_ess(result: Any, gt: float) -> Optional[int]:
    """The clean calibration count of the query's irradiance regime, for a model whose sidecar records it (models
    trained on what survives cleaning, src.quality); None for older sidecars, which keep their earlier behaviour.
    For an unweighted split-conformal interval the effective sample of a Mondrian stratum is its count."""
    from src.evaluate import gt_regime_label
    from src.site_data import split_model_name
    base, site = split_model_name(str(result.model_name))
    if not site:
        return None
    try:
        from src.predict import _model
        counts = _model(base, site)[1]["conformal"].get("calibration_rows_by_regime")
    except Exception:  # noqa: BLE001  (a model without a sidecar on this path)
        return None
    if not counts:
        return None
    return int(counts.get(str(gt_regime_label([gt]).iloc[0]), 0))
