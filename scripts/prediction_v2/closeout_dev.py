"""Closeout C1 (alpha sweep) and C2a (accepted-set coverage on the dev calibration surface).

Pre-registration addendum `7f00a1d`. DEV ONLY: the calibration parquets (dev out-of-fold residuals) plus the fold
assignment re-derived from dev rows. The evaluation period is never built: `assert_not_touching_test` guards it.

    python scripts/prediction_v2/closeout_dev.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import CSI_EDGES, HOURS, MIN_CELL, OUT, P_RATED, assert_not_touching_test, load_json, save_json

from src.clean import load_clean
from src.conformal_context import CONTEXT_COLUMNS, ess_threshold, weighted_halfwidths
from src.features import build_conditional_matrix, build_forecast_matrix, evaluation_context, forecast_context
from src.splits import cv_folds, holdout_days

ALPHAS = (0.30, 0.20, 0.10, 0.05, 0.01)
NAMES = {"performance": "PV performance model", "forecast_h10": "PV power forecast, h = 10 min",
         "forecast_h30": "PV power forecast, h = 30 min", "forecast_h60": "PV power forecast, h = 60 min"}


def fold_ids(key: str, sel: dict, df, dev_idx, test_idx, rows: np.ndarray) -> np.ndarray:
    """Inner-fold id of each calibration row (the same folds dev_prepare used), from dev rows only."""
    if key == "performance":
        X, _, _ = build_conditional_matrix(df, sel["performance_feature_set"])
        dev = X.index.intersection(dev_idx)
        folds = cv_folds("conditional", evaluation_context(df).loc[dev])
    else:
        h = int(key.split("h")[1])
        X, _, _ = build_forecast_matrix(df, h, "lags_solar")
        dev = X.index.intersection(dev_idx)
        folds = cv_folds("forecast", forecast_context(df, h).loc[dev])
    assert_not_touching_test(dev, test_idx)
    f = pd.Series(-1, index=dev)
    for k, (_, va) in enumerate(folds):
        f.iloc[va] = k
    return f.reindex(rows).to_numpy()


def surface(cal: pd.DataFrame, fold: np.ndarray, scheme: str, param: float, rbf_h: float, alpha: float):
    """Cross-fold half-widths (scheme at alpha) and RBF ESS for every calibration row."""
    A = cal[list(CONTEXT_COLUMNS)].to_numpy(float)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    Z, res = (A - mu) / sd, cal["res"].to_numpy(float)
    hw, ess = np.full(len(cal), np.nan), np.full(len(cal), np.nan)
    for k in np.unique(fold):
        q, c = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        hw[q], _ = weighted_halfwidths(Z[q], Z[c], res[c], scheme, param, alpha)
        _, ess[q] = weighted_halfwidths(Z[q], Z[c], res[c], "rbf", rbf_h, alpha)
    return hw, ess


def csi_bin(x):
    return np.where(x < CSI_EDGES[0], "overcast", np.where(x < CSI_EDGES[1], "partly cloudy", "clear"))


def strat(cov: np.ndarray, keep: np.ndarray, cal: pd.DataFrame) -> dict:
    hour = pd.DatetimeIndex(cal["time"]).hour.to_numpy()
    cb = csi_bin(cal["csi_real"].to_numpy())
    out = {}
    for name, lab, levels in (("hour", hour, HOURS), ("csi_bin", cb, ("overcast", "partly cloudy", "clear"))):
        rows = []
        for lv in levels:
            m = keep & (lab == lv)
            n = int(m.sum())
            rows.append({name: lv if name == "csi_bin" else int(lv), "n": n,
                         "picp": float(cov[m].mean()) if n >= MIN_CELL else None,
                         "status": "scored" if n >= MIN_CELL else f"insufficient (n = {n})"})
        out[name] = rows
    return out


def describe(m: np.ndarray, cal: pd.DataFrame) -> dict:
    if not m.any():
        return {"n": 0}
    t = pd.DatetimeIndex(cal["time"])[m]
    return {"n": int(m.sum()), "mean_hour": float(np.mean(np.asarray(t.hour + t.minute / 60, float))),
            "mean_month": float(np.mean(np.asarray(t.month, float))),
            "mean_csi": float(cal["csi_real"].to_numpy()[m].mean()), "mean_pred_w": float(cal["pred"].to_numpy()[m].mean())}


def accepted_set(res: np.ndarray, hw: np.ndarray, a7: np.ndarray, cal: pd.DataFrame, nominal: float) -> dict:
    """C2: coverage on the A7-accepted set and on a width-based rule's accepted set at a matched count."""
    cov = res <= hw
    m = int(a7.sum())
    widest = np.zeros(len(hw), bool)
    if m:
        order = np.argsort(-np.where(np.isfinite(hw), hw, np.inf), kind="stable")   # widest first, ties by row order
        widest[order[:m]] = True
    out = {}
    for name, abst in (("a7", a7), ("width", widest)):
        keep = ~abst
        out[name] = {"abstained": int(abst.sum()), "accepted": int(keep.sum()),
                     "picp_accepted": float(cov[keep].mean()), "gap_vs_nominal": float(cov[keep].mean() - nominal),
                     "picp_abstained": float(cov[abst].mean()) if abst.any() else None,
                     "strata": strat(cov, keep, cal), "accepted_profile": describe(keep, cal),
                     "abstained_profile": describe(abst, cal)}
    out["overlap_a7_width"] = int((a7 & widest).sum())
    return out


def main() -> None:
    sel = load_json("selection.json")
    df = load_clean()
    dev_idx, test_idx = holdout_days(df)
    out = {"preregistration": "artifacts/prediction_v2/preregistration.md addendum (commit 7f00a1d)",
           "surface": "dev calibration surface (cross-fold out-of-fold residuals); zero evaluation-period rows read",
           "alphas": ALPHAS, "models": {}}
    for key in NAMES:
        m = sel["models"][key]
        te = m["track_e"]
        cand = te["candidates"][te["selected_candidate"]]
        cal = pd.read_parquet(OUT / f"calibration_{key}.parquet")
        assert_not_touching_test(pd.Index(cal["row"]), test_idx)
        fold = fold_ids(key, sel, df, dev_idx, test_idx, cal["row"].to_numpy())
        assert (fold >= 0).all()
        y, pred, res = cal["y"].to_numpy(float), cal["pred"].to_numpy(float), cal["res"].to_numpy(float)
        sign = np.where(np.arange(len(y)) % 2 == 0, 1.0, -1.0)
        claims = {"true": np.round(y, 1), "false_10": y + sign * 0.10 * P_RATED, "false_25": y + sign * 0.25 * P_RATED}
        rows, acc = [], None
        for a in ALPHAS:
            hw, ess = surface(cal, fold, cand["scheme"], cand["param"], te["a7_rbf_bandwidth"], a)
            a7 = (ess < ess_threshold(a)) | ~np.isfinite(hw)
            r = {"alpha": a, "level": 1 - a, "ess_threshold": ess_threshold(a), "n_claims_per_class": int(len(y)),
                 "a7_rate": float(a7.mean()), "a7_count": int(a7.sum()),
                 "mean_half_width_w": float(np.mean(hw[np.isfinite(hw)])), "n_infinite": int((~np.isfinite(hw)).sum())}
            for cname, v in claims.items():
                nr = (~a7) & (np.abs(v - pred) <= hw)
                r[f"{cname}_not_refuted"] = float(nr.mean())
                if cname != "true":
                    r[f"{cname}_accepted_mean_offset_from_truth_w"] = float(np.abs(v - y)[nr].mean()) if nr.any() else None
                    r[f"{cname}_accepted_mean_distance_from_prediction_w"] = (
                        float(np.abs(v - pred)[nr].mean()) if nr.any() else None)
            nr_any = np.concatenate([(~a7) & (np.abs(claims[c] - pred) <= hw) for c in ("false_10", "false_25")])
            vals = np.concatenate([np.abs(claims[c] - y) for c in ("false_10", "false_25")])
            r["false_all_accepted_mean_offset_from_truth_w"] = float(vals[nr_any].mean()) if nr_any.any() else None
            rows.append(r)
            if a == 0.10:
                acc = accepted_set(res, hw, a7, cal, 1 - a)
            print(f"{key} a={a}: true {r['true_not_refuted']:.3f} f10 {r['false_10_not_refuted']:.3f} "
                  f"f25 {r['false_25_not_refuted']:.3f} A7 {r['a7_count']} hw {r['mean_half_width_w']:.1f}")
        ok = [r["alpha"] for r in sorted(rows, key=lambda r: r["alpha"]) if r["false_10_not_refuted"] <= 0.10]
        out["models"][key] = {"name": NAMES[key], "scheme": te["selected_candidate"],
                              "a7_rbf_bandwidth": te["a7_rbf_bandwidth"], "sweep": rows,
                              "rule_alpha": ok[0] if ok else 0.30, "accepted_set_alpha_0.10": acc}
    perf = out["models"]["performance"]
    out["shipped_alpha"] = {"alpha": perf["rule_alpha"],
                            "rule": "smallest alpha whose false (+-0.10*P_rated) NOT_REFUTED rate for the PV performance "
                                    "model on the dev surface is <= 0.10; else 0.30",
                            "applies_to": "timed what-if path (PV performance model); untimed queries keep 0.10",
                            "would_be_alpha_forecasters": {k: out["models"][k]["rule_alpha"] for k in NAMES if k != "performance"}}
    save_json(out, "closeout_dev.json")
    print("shipped alpha:", out["shipped_alpha"])
    for k, v in out["models"].items():
        a = v["accepted_set_alpha_0.10"]
        print(k, "A7 abstained", a["a7"]["abstained"], "PICP acc", round(a["a7"]["picp_accepted"], 4),
              "| width acc", round(a["width"]["picp_accepted"], 4), "overlap", a["overlap_a7_width"])


if __name__ == "__main__":
    main()
