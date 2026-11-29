"""Where a site's model needs data: A7 read from the other side. Read-only; nothing is refitted.

A7 fires where the effective calibration sample ESS = (sum w)^2 / sum w^2 falls below (1 - alpha) / alpha: no valid
interval can be issued there. Here the same ESS, with the same context weighting the interval machinery uses
(src.conformal_context: RBF weights over the standardised 7-dimensional context at the pre-registered A7 bandwidth),
is evaluated at every calibration context, leave-one-out (a row never counts itself), and summarised over a grid of
irradiance x module temperature spanning THIS site's own validity domain.

Cell states:
  ok              median ESS meets the requirement
  short           median ESS below it: measurements here would extend the valid range
  no measurements a physically reachable state the calibration set never saw
  unreachable     outside what a module can be at that irradiance (Faiman steady state over this site's own air
                  temperature and wind ranges): not a gap, not drawn

Per site only: a site without a context-aware calibration set gets ``available: False`` and the reason. This changes
nothing about when A7 fires; it reports the same quantity. No claim is made about how much accuracy would improve.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG, PROJECT_ROOT

N_IRRADIANCE_BINS = 10        # CONFIG: grid resolution over the site's own irradiance domain
N_TEMPERATURE_BINS = 8        # CONFIG: over its own module-temperature domain
FILE = "ess_map.json"


def _r(x: float) -> str:
    v = int(round(x))
    return str(0 if v == 0 else v)


def _unavailable(site_id: str, reason: str) -> dict:
    return {"site_id": site_id, "available": False, "reason": reason}


def _loo_ess(Zq: np.ndarray, Zc: np.ndarray, h: float, block: int = 512) -> np.ndarray:
    """ESS at each calibration context against all OTHER calibration contexts (its own weight, exp(0) = 1, removed)."""
    out = np.empty(len(Zq))
    for i in range(0, len(Zq), block):
        A = Zq[i:i + block]
        d2 = np.maximum((A * A).sum(1)[:, None] + (Zc * Zc).sum(1)[None, :] - 2 * A @ Zc.T, 0.0)
        w = np.exp(-d2 / (2.0 * h * h))
        tot, sq = w.sum(1) - 1.0, (w * w).sum(1) - 1.0
        out[i:i + block] = tot ** 2 / np.maximum(sq, 1e-300)
    return out


def compute(site_id: str) -> dict:
    from src.conformal_context import CONTEXT_COLUMNS, ContextConformal, ess_threshold
    from src.registry import site_metadata
    from src.site_data import load_site_clean
    meta = site_metadata(site_id)
    cal_rel = meta.get("context_calibration")
    if not cal_rel:
        return _unavailable(site_id, "this site has no context-aware calibration set, so A7's effective sample is not "
                                     "defined for it (its intervals are split-conformal by irradiance regime)")
    cal = pd.read_parquet(PROJECT_ROOT / cal_rel["calibration"])
    sel = json.loads((PROJECT_ROOT / cal_rel["selection"]).read_text(encoding="utf-8"))["models"]["performance"]["track_e"]
    h = float(sel["a7_rbf_bandwidth"])
    alpha = CFG.CONFORMAL_ALPHA
    need = ess_threshold(alpha)
    cc = ContextConformal("rbf", h, h, alpha).fit(cal, cal["res"].to_numpy())
    ess = _loo_ess(cc.Zc_, cc.Zc_, h)
    rec = load_site_clean(site_id)[["timestamp", "module_temp", "ambient_temp", "wind_speed"]]
    df = pd.DataFrame({"time": pd.to_datetime(cal["time"]), "irradiance": cal["gt_origin"].to_numpy(float), "ess": ess})
    df = df.merge(rec.rename(columns={"timestamp": "time"}), on="time", how="left")
    df = df.dropna(subset=["module_temp"])
    dom = meta.get("validity_domain") or {}
    g_lo, g_hi = dom.get("irradiance", {}).get("min", df.irradiance.min()), dom.get("irradiance", {}).get("max", df.irradiance.max())
    t_lo, t_hi = dom.get("module_temp", {}).get("min", df.module_temp.min()), dom.get("module_temp", {}).get("max", df.module_temp.max())
    ge = np.linspace(g_lo, g_hi, N_IRRADIANCE_BINS + 1)
    te = np.linspace(t_lo, t_hi, N_TEMPERATURE_BINS + 1)
    # physically reachable module temperatures at irradiance G (Faiman steady state, this site's own ranges)
    u0, u1 = CFG.FAIMAN_U0_U1
    ta_lo, ta_hi = float(rec["ambient_temp"].min()), float(rec["ambient_temp"].max())
    ws_hi = float(rec["wind_speed"].max()) if rec["wind_speed"].notna().any() else 0.0
    cells = []
    for i in range(N_IRRADIANCE_BINS):
        for j in range(N_TEMPERATURE_BINS):
            gl, gh, tl, th = ge[i], ge[i + 1], te[j], te[j + 1]
            tmin = ta_lo + gl / (u0 + u1 * ws_hi)
            tmax = ta_hi + gh / u0
            reachable = not (th < tmin or tl > tmax)
            m = df.irradiance.between(gl, gh, inclusive="left" if i < N_IRRADIANCE_BINS - 1 else "both") & \
                df.module_temp.between(tl, th, inclusive="left" if j < N_TEMPERATURE_BINS - 1 else "both")
            n = int(m.sum())
            med = float(df.loc[m, "ess"].median()) if n else None
            state = ("unreachable" if not reachable else "no measurements" if n == 0 else
                     "ok" if med >= need else "short")
            cells.append({"g_lo": round(float(gl), 1), "g_hi": round(float(gh), 1), "t_lo": round(float(tl), 1),
                          "t_hi": round(float(th), 1), "n": n, "ess_median": None if med is None else round(med, 2),
                          "ess_min": round(float(df.loc[m, "ess"].min()), 2) if n else None,
                          "share_below": round(float((df.loc[m, "ess"] < need).mean()), 3) if n else None,
                          "state": state})

    def label(c, kind):
        return {"irradiance": f"{_r(c['g_lo'])}-{_r(c['g_hi'])} W/m²", "module_temp": f"{_r(c['t_lo'])}-{_r(c['t_hi'])} °C",
                "ess_median": c["ess_median"], "ess_min": c["ess_min"], "n": c["n"], "needs": round(need, 1),
                "kind": kind}
    # ordered: whole cells short of the requirement; cells where part of the observed states are short; reachable
    # states never observed. Each is "what would extend the valid range", never an accuracy claim.
    short = sorted((c for c in cells if c["state"] == "short"), key=lambda c: c["ess_median"])
    partly = sorted((c for c in cells if c["state"] == "ok" and c["share_below"]), key=lambda c: c["ess_min"])
    empty = [c for c in cells if c["state"] == "no measurements"]
    needs = ([label(c, "median below the requirement") for c in short]
             + [label(c, "some observed states below the requirement") for c in partly]
             + [label(c, "reachable but never measured") for c in empty])
    return {"site_id": site_id, "available": True, "alpha": alpha, "ess_required": need, "rbf_bandwidth": h,
            "n_calibration": int(len(cal)), "n_mapped": int(len(df)), "loo": True,
            "irradiance_edges": [round(float(x), 1) for x in ge], "module_temp_edges": [round(float(x), 1) for x in te],
            "reachability": {"model": "Faiman steady state", "u0_u1": [u0, u1], "ambient_range": [ta_lo, ta_hi],
                             "wind_max": ws_hi},
            "cells": cells, "data_needs": needs,
            "counts": {s: sum(c["state"] == s for c in cells) for s in ("ok", "short", "no measurements", "unreachable")},
            "share_of_calibration_below": round(float((df["ess"] < need).mean()), 4)}


def write(site_id: str) -> dict:
    from src.registry import site_dir
    out = compute(site_id)
    (site_dir(site_id) / FILE).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def load(site_id: str) -> Optional[dict]:
    from src.registry import site_dir
    p = site_dir(site_id) / FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
