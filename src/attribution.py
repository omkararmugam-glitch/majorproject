"""Feature attribution for ONE conditional prediction: exact Shapley values over the raw inputs.

"Why is output low?" is answered by the attribution of the actual prediction, not by generic physics.

Players: the supplied raw inputs (irradiance, module temperature, air temperature, wind speed); the
timestamp, when given, is context held fixed (it is not a player). The value of a coalition S is the
model's mean prediction over a fixed background sample when the inputs in S take the query's values and
the others take each background row's values (interventional Shapley). With 4 players all 16
coalitions are evaluated exactly — no sampling, no approximation, deterministic — in ONE batched model
call through the same feature code path as training (``conditional_features``). This is what SHAP's
interventional TreeExplainer/KernelExplainer estimate; computing it exactly removes the dependency.

Efficiency holds by construction: base + sum(attributions) = the model's raw prediction for the query.
The background is ``CFG.SHAP_BACKGROUND_N`` training-day trainable rows (fixed seed), so attributions are
relative to "a typical daylight sample of the 2010 training data".

Forecast predictions (lag features of a history window) are not attributed: their inputs are not four
independent raw values. The result says so instead of inventing an attribution.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import factorial
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, WIND_SPEED

PLAYERS = ((IRRADIANCE, "irradiance"), (MODULE_TEMP, "module temperature"), (AMBIENT_TEMP, "air temperature"),
           (WIND_SPEED, "wind speed"))


@lru_cache(maxsize=1)
def background() -> pd.DataFrame:
    from src.predict import _clean_frame, _test_days
    df = _clean_frame()
    d = df.loc[df["is_trainable"] & ~df[CFG.TIME_COL].dt.normalize().isin(_test_days())]
    return d.sample(n=min(CFG.SHAP_BACKGROUND_N, len(d)), random_state=CFG.RANDOM_SEED)[[c for c, _ in PLAYERS]]


def shapley_conditional(result) -> Optional[dict]:
    """Exact Shapley attribution of a CONDITIONAL / HISTORICAL ``PredictionResult``; None when not applicable."""
    from src.features import conditional_features
    from src.predict import _model
    if result.predicted_pmax is None or result.mode.value not in ("conditional", "historical") or "@" in result.model_name:
        return None
    model, meta = _model(result.model_name)
    x = {IRRADIANCE: result.inputs.gt, MODULE_TEMP: result.inputs.temp_mid_avg, AMBIENT_TEMP: result.inputs.tamb,
         WIND_SPEED: result.inputs.ws}
    players = [(c, label) for c, label in PLAYERS if x[c] is not None and not (isinstance(x[c], float) and np.isnan(x[c]))]
    bg = background()
    n, m = len(players), len(bg)
    coalitions = [frozenset(s) for r in range(n + 1) for s in combinations(range(n), r)]
    frames = []
    for S in coalitions:
        f = bg.copy()
        for i in S:
            f[players[i][0]] = float(x[players[i][0]])
        frames.append(f)
    rows = pd.concat(frames, ignore_index=True)
    ts = pd.Timestamp(result.inputs.timestamp) if result.inputs.timestamp is not None else pd.NaT
    rows[CFG.TIME_COL] = ts
    X = conditional_features(rows, meta["feature_set"], features=meta["features"])
    pred = np.asarray(model.predict(X), dtype=float).reshape(len(coalitions), m).mean(axis=1)
    v = dict(zip(coalitions, pred))
    phi = {}
    for i in range(n):
        tot = 0.0
        for S in coalitions:
            if i in S:
                continue
            w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
            tot += w * (v[S | {i}] - v[S])
        phi[players[i][1]] = float(tot)
    full = float(v[frozenset(range(n))])
    base = float(v[frozenset()])
    return {"method": "exact interventional Shapley (all 2^n coalitions)", "background_n": m,
            "background": "training-day trainable rows of the 2010 data (fixed seed)",
            "timestamp_fixed": result.inputs.timestamp is not None,
            "base_value": base, "raw_prediction": full, "attributions": phi,
            "efficiency_gap": full - base - sum(phi.values())}


def describe(attr: dict) -> str:
    """One sentence for MODEL evidence, numbers rounded to 0.1 W (the evidence then carries them verbatim)."""
    parts = ", ".join(f"{k} {v:+.1f} W" for k, v in sorted(attr["attributions"].items(), key=lambda kv: -abs(kv[1])))
    return (f"Attribution of this prediction (exact Shapley over the inputs, relative to the average prediction "
            f"{attr['base_value']:.1f} W over {attr['background_n']} typical training samples): {parts}.")
