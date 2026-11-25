"""Closeout C3 (A7 by learning-curve volume) and C2b (accepted-set coverage on the learning-curve blocks). DEV ONLY.

Pre-registration addendum `7f00a1d`. Part A's learning-curve configuration (gradient boosting, the persisted
conditional_env_time hyperparameters) is refitted on the same contiguous dev-day blocks; calibration = out-of-fold
residuals inside the block; queries = every dev row outside the block. No evaluation-period row is read.

    python scripts/prediction_v2/closeout_lc.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from common import ROOT, assert_not_touching_test, save_json

from closeout_dev import accepted_set
from src.clean import load_clean
from src.config import CFG
from src.conformal_context import CONTEXT_COLUMNS, context_frame, ess_threshold, weighted_halfwidths
from src.features import build_conditional_matrix, evaluation_context
from src.learning_curve import _block_mask
from src.models import load_model
from src.solar import solar_features
from src.splits import day_blocked_kfold, holdout_days

VOLUMES = (7, 14, 30, 61, 91, 182)
STARTS = (1, 4, 7, 10)
ALPHA, RBF_H, K_MAX = 0.10, 0.5, 200
T = CFG.TIME_COL


def one(L, m, X, y, ctx, dev, dates, dev_days, est0, year):
    start = dev_days[dev_days >= pd.Timestamp(year=year, month=m, day=1)][0]
    mask = _block_mask(dates, start, L)
    tr, q = dev[mask], dev[~mask]
    n_days = int(dates[mask].nunique())
    K = min(5, n_days)
    oof = np.full(len(tr), np.nan)
    for a, b in day_blocked_kfold(ctx.loc[tr], k=K):
        oof[b] = clone(est0).fit(X.loc[tr].iloc[a], y.loc[tr].iloc[a]).predict(X.loc[tr].iloc[b])
    pred_q = clone(est0).fit(X.loc[tr], y.loc[tr]).predict(X.loc[q])
    yc, yq = y.loc[tr].to_numpy(float), y.loc[q].to_numpy(float)

    def frame(idx, pred):
        t = ctx.loc[idx, T].to_numpy()
        csi = solar_features(t, gt=ctx.loc[idx, "irradiance"].to_numpy(float))["clearsky_index"].to_numpy()
        f = context_frame(t, csi, pred)
        f["time"], f["csi_real"], f["pred"] = pd.DatetimeIndex(t), csi, pred
        return f

    cal, qf = frame(tr, oof), frame(q, pred_q)
    A = cal[list(CONTEXT_COLUMNS)].to_numpy(float)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    Zc, Zq = (A - mu) / sd, (qf[list(CONTEXT_COLUMNS)].to_numpy(float) - mu) / sd
    res_c = np.abs(yc - oof)
    k = min(K_MAX, len(res_c))
    hw, _ = weighted_halfwidths(Zq, Zc, res_c, "knn", k, ALPHA)
    _, ess = weighted_halfwidths(Zq, Zc, res_c, "rbf", RBF_H, ALPHA)
    a7 = (ess < ess_threshold(ALPHA)) | ~np.isfinite(hw)
    res_q = np.abs(yq - pred_q)
    acc = accepted_set(res_q, hw, a7, qf, 1 - ALPHA)
    return {"days": L, "start_month": m, "start": start.date().isoformat(), "n_days_with_data": n_days,
            "n_calibration": int(len(tr)), "knn_k": k, "n_queries": int(len(q)),
            "a7_rate": float(a7.mean()), "a7_count": int(a7.sum()),
            "ess_quartiles": [float(x) for x in np.quantile(ess, [0.25, 0.5, 0.75])],
            "ess_below_threshold_share": float((ess < ess_threshold(ALPHA)).mean()),
            "n_infinite_interval": int((~np.isfinite(hw)).sum()),
            "picp_all_queries": float((res_q <= hw).mean()), "dev_query_mae": float(res_q.mean()),
            "accepted_set": acc}


def main() -> None:
    df = load_clean()
    dev_idx, test_idx = holdout_days(df)
    X, y, _ = build_conditional_matrix(df, "env_time")
    dev = X.index.intersection(dev_idx)
    assert_not_touching_test(dev, test_idx)
    ctx = evaluation_context(df).loc[dev]
    est0, meta = load_model("conditional_env_time")
    dates = df.loc[dev, T].dt.normalize()
    dev_days = pd.DatetimeIndex(sorted(dates.unique()))
    year = int(df[T].dt.year.mode().iloc[0])
    runs = Parallel(n_jobs=24, verbose=5)(delayed(one)(L, m, X, y, ctx, dev, dates, dev_days, est0, year)
                                          for L in VOLUMES for m in STARTS)
    by = {}
    for L in VOLUMES:
        r = [x for x in runs if x["days"] == L]
        by[L] = {"a7_rate_mean": float(np.mean([x["a7_rate"] for x in r])),
                 "a7_rate_range": [min(x["a7_rate"] for x in r), max(x["a7_rate"] for x in r)],
                 "ess_median_mean": float(np.mean([x["ess_quartiles"][1] for x in r])),
                 "picp_a7_accepted_mean": float(np.mean([x["accepted_set"]["a7"]["picp_accepted"] for x in r])),
                 "picp_width_accepted_mean": float(np.mean([x["accepted_set"]["width"]["picp_accepted"] for x in r])),
                 "picp_all_mean": float(np.mean([x["picp_all_queries"] for x in r])),
                 "dev_query_mae_mean": float(np.mean([x["dev_query_mae"] for x in r]))}
    below = [L for L in VOLUMES if by[L]["a7_rate_mean"] < 0.05]
    lc = json.loads((ROOT / "artifacts/results/learning_curve.json").read_text(encoding="utf-8"))
    acc_x = lc["feature_sets"]["env_time"]
    out = {"preregistration": "artifacts/prediction_v2/preregistration.md addendum C3 (commit 7f00a1d)",
           "surface": "dev rows only: calibration inside each block, queries outside it; zero evaluation-period rows",
           "model": f"{meta['model_name']} {meta['best_params']} (conditional_env_time, Part A learning-curve config)",
           "alpha": ALPHA, "rbf_bandwidth": RBF_H, "ess_threshold": ess_threshold(ALPHA), "runs": runs,
           "by_volume": by,
           "a7_crossover_days": below[0] if below else None,
           "a7_crossover_rule": "smallest volume whose mean A7 firing rate across starts is below 5 %",
           "accuracy_crossover_days_part_a": acc_x.get("crossover_mean_days"),
           "accuracy_crossover_all_starts_part_a": acc_x.get("crossover_all_starts_days"),
           "accuracy_crossover_surface": "Part A, evaluation period (existing artifact learning_curve.json), not recomputed"}
    save_json(out, "closeout_lc.json")
    for L in VOLUMES:
        b = by[L]
        print(f"{L:4d} d: A7 {b['a7_rate_mean']:.3f} {b['a7_rate_range']} ESS med {b['ess_median_mean']:.1f} | PICP all "
              f"{b['picp_all_mean']:.3f} A7-acc {b['picp_a7_accepted_mean']:.3f} width-acc {b['picp_width_accepted_mean']:.3f}"
              f" | dev MAE {b['dev_query_mae_mean']:.2f}")
    print("A7 crossover", out["a7_crossover_days"], "| accuracy crossover (Part A)", out["accuracy_crossover_days_part_a"],
          out["accuracy_crossover_all_starts_part_a"])


if __name__ == "__main__":
    main()
