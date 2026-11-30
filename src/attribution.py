"""Feature attribution for ONE conditional prediction: exact GROUP Shapley values over the raw inputs.

Players: irradiance; temperature (module and air TOGETHER, one player); wind speed. The timestamp, when given,
is context held fixed (it is not a player). The value of a coalition S is the model's mean prediction over a
fixed background sample when the inputs in S take the query's values and the others take each background
row's values (interventional Shapley). All 2^3 coalitions are evaluated exactly, in ONE batched model call
through the same feature code path as training (``conditional_features``). Efficiency holds by construction:
base + sum(attributions) = the model's raw prediction.

Why temperature is one player: module and air temperature are correlated (r = 0.78 on the background sample),
and Shapley values split credit between correlated inputs. Attributed separately, a 65 degC module was
reported as air -6.5 W, module -2.8 W, i.e. "air temperature reduced output", while the mechanism is the
module's temperature. The per-input split is deliberately neither computed nor stored, so it cannot be quoted.

LIMITS: attributions describe the MODEL, they are not causal. Grouping does not remove the other correlation:
irradiance heats the module (r = 0.76 with module temperature), so the irradiance and thermal terms still
share credit, and interventional Shapley evaluates input combinations that do not occur physically.

Forecast predictions (lag features of a history window) are not attributed.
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

THERMAL = "temperature (module and air combined)"
GROUPS = (((IRRADIANCE,), "irradiance"), ((MODULE_TEMP, AMBIENT_TEMP), THERMAL), ((WIND_SPEED,), "wind speed"))


@lru_cache(maxsize=8)
def background(site_id: str) -> pd.DataFrame:
    """Background rows from THIS site's training days (never another site's record)."""
    from src.predict import _clean_frame, _test_days
    df = _clean_frame(site_id)
    d = df.loc[df["is_trainable"] & ~df[CFG.TIME_COL].dt.normalize().isin(_test_days(site_id))]
    return d.sample(n=min(CFG.SHAP_BACKGROUND_N, len(d)), random_state=CFG.RANDOM_SEED)[[c for cols, _ in GROUPS for c in cols]]


def shapley_conditional(result) -> Optional[dict]:
    """Exact Shapley attribution of a CONDITIONAL / HISTORICAL ``PredictionResult``; None when not applicable."""
    from src.features import conditional_features
    from src.predict import _model
    from src.site_data import split_model_name
    base, site = split_model_name(result.model_name)
    if result.predicted_pmax is None or result.mode.value not in ("conditional", "historical") or site is None:
        return None
    model, meta = _model(base, site)
    x = {IRRADIANCE: result.inputs.gt, MODULE_TEMP: result.inputs.temp_mid_avg, AMBIENT_TEMP: result.inputs.tamb,
         WIND_SPEED: result.inputs.ws}
    present = {c for c, v in x.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}
    players = [(kept, label) for cols, label in GROUPS if (kept := [c for c in cols if c in present])]
    bg = background(site)
    n, m = len(players), len(bg)
    coalitions = [frozenset(s) for r in range(n + 1) for s in combinations(range(n), r)]
    frames = []
    for S in coalitions:
        f = bg.copy()
        for i in S:
            for col in players[i][0]:
                f[col] = float(x[col])
        frames.append(f)
    rows = pd.concat(frames, ignore_index=True)
    ts = pd.Timestamp(result.inputs.timestamp) if result.inputs.timestamp is not None else pd.NaT
    rows[CFG.TIME_COL] = ts
    from src.registry import site_geometry_or_none
    X = conditional_features(rows, meta["feature_set"], features=meta["features"],
                             site=site_geometry_or_none(meta.get("site_id")))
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
    return {"method": "exact interventional group Shapley (all coalitions; module + air temperature are one player)", "background_n": m,
            "background": "training-day trainable rows of the 2010 data (fixed seed)",
            "timestamp_fixed": result.inputs.timestamp is not None,
            "base_value": base, "raw_prediction": full, "attributions": phi,
            "efficiency_gap": full - base - sum(phi.values())}


def describe(attr: dict) -> str:
    """The attribution as words of DIRECTION plus a magnitude, so a sign cannot be lost when it is quoted."""
    parts = [f"{k} {'raised' if v >= 0 else 'lowered'} it by {abs(v):.1f} W"
             for k, v in sorted(attr["attributions"].items(), key=lambda kv: -abs(kv[1]))]
    return (f"Model attribution, relative to the average prediction of {attr['base_value']:.1f} W: "
            f"{', '.join(parts)}. Module and air temperature are correlated, so only their combined effect is "
            f"reported; attributions describe the model and are not physical causes.")


def attribution_sentence(content: str) -> str:
    """The attribution statement inside a MODEL evidence text (the premise for checking attribution claims)."""
    i = content.find("Model attribution, relative to")
    if i < 0:
        return ""
    j = content.find(" Module and air temperature are correlated", i)
    return content[i:] if j < 0 else content[i:j]
