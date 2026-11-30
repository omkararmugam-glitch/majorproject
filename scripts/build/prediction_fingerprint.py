"""Fingerprint the frozen site's predictions (every model kind the agent's tools call), to prove a refactor changed no
number. Prints one JSON object; run before and after a change and compare.

    python scripts/build/prediction_fingerprint.py > before.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    import logging
    logging.disable(logging.CRITICAL)
    import pandas as pd

    from src.predict import predict_conditional, predict_forecast
    from src.site_data import load_site_clean
    sid = "hit_2010"
    out = {}
    cases = [(800, 50, 32, 2.5, "2010-05-14 12:00"), (300, 30, 25, 1.0, "2010-12-21 10:00"),
             (1700, 55, 38, 3.0, "2010-06-15 12:00"), (1450, 60, 40, 2.0, "2010-07-01 12:00"),
             (900, 80, 45, 0.5, "2010-04-01 13:00"), (50, 20, 18, 1.0, "2010-03-01 09:00"), (800, 50, 32, 2.5, None)]
    for g, tm, ta, ws, ts in cases:
        r = predict_conditional(g, tm, ta, ws, timestamp=pd.Timestamp(ts) if ts else None, site_id=sid)
        out[f"cond {g} {ts}"] = [r.predicted_pmax, r.prediction_interval, [str(x) for x in r.ood_reasons], r.model_name]
        try:
            from src.interval_runtime import annotate
            a = annotate(r)
            out[f"interval {g} {ts}"] = None if a is None else {k: str(v) for k, v in
                                                                (a.items() if isinstance(a, dict) else vars(a).items())}
        except Exception as exc:  # noqa: BLE001
            out[f"interval {g} {ts}"] = f"{type(exc).__name__}"
    clean = load_site_clean(sid)
    for end in ("2010-05-14 12:00", "2010-09-20 11:00"):
        hist = clean[clean["timestamp" if "timestamp" in clean else clean.columns[0]] <= end].tail(40) \
            if "timestamp" in clean else None
        if hist is None:
            from src.config import CFG
            hist = clean[clean[CFG.TIME_COL] <= end].tail(40)
        for h in (10, 30, 60):
            try:
                r = predict_forecast(hist, h, site_id=sid)
                out[f"fc{h} {end}"] = [r.predicted_pmax, r.prediction_interval, r.model_name]
            except Exception as exc:  # noqa: BLE001
                out[f"fc{h} {end}"] = f"{type(exc).__name__}: {exc}"[:120]
    from src.physics_model import predict_physics
    from src.registry import site_metadata
    m = site_metadata(sid)
    r = predict_physics(500.0, 20.0, 1.0, pd.Timestamp("2010-12-21 12:00"), m["latitude"], m["longitude"], m["tilt"],
                        m["azimuth"], 205.0, utc_offset_hours=5.5, altitude=200.0) \
        if "altitude" in predict_physics.__code__.co_varnames else \
        predict_physics(500.0, 20.0, 1.0, pd.Timestamp("2010-12-21 12:00"), m["latitude"], m["longitude"], m["tilt"],
                        m["azimuth"], 205.0, utc_offset_hours=5.5)
    out["physics ghi"] = [r.predicted_pmax, r.inputs.gt]
    print(json.dumps(out, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
