"""Track D (pre-registered, section 6): the physics feature block on the PV performance model (Task 1).

Dev period only. Base env_time; base + whole block; base + block minus each of 7 units. Gradient boosting with
the base's Part A selection (max_depth 3), no re-gridding, the same 10 day-blocked folds, seed 42. One run per
configuration: a configuration already on disk is never recomputed.

    python scripts/prediction_v2/track_d.py
"""
from __future__ import annotations

import time

from common import OUT, ROOT, SEED, assert_not_touching_test, load_json, save_json, se  # noqa: F401

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor

from src.clean import load_clean
from src.config import CFG
from src.features import (CONDITIONAL_FEATURE_SETS, PHYSICS_BLOCK, PHYSICS_BLOCK_UNITS, assert_no_leakage,
                          build_conditional_matrix, evaluation_context)
from src.leakage import detect_leakage
from src.splits import cv_folds, holdout_days

PARTS = OUT / "track_d_parts"
PARTS.mkdir(exist_ok=True)


def gb():
    return GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=SEED,
                                     max_depth=3)


def fit_fold(cols, k, tr, va, X, y):
    m = gb().fit(X.iloc[tr][cols], y.iloc[tr])
    p = m.predict(X.iloc[va][cols])
    return k, float(np.abs(p - y.iloc[va].to_numpy()).mean()), p


def main() -> None:
    df = load_clean()
    dev_idx, test_idx = holdout_days(df)
    X, y, names = build_conditional_matrix(df, "env_time_physics")
    dev = X.index.intersection(dev_idx)
    assert_not_touching_test(dev, test_idx)
    Xd, yd = X.loc[dev], y.loc[dev]
    folds = cv_folds("conditional", evaluation_context(df).loc[dev])
    base = list(CONDITIONAL_FEATURE_SETS["env_time"])
    configs = {"base": base, "whole_block": base + list(PHYSICS_BLOCK)}
    for unit, cols in PHYSICS_BLOCK_UNITS.items():
        configs[f"block_minus_{unit}"] = base + [c for c in PHYSICS_BLOCK if c not in cols]

    # leakage: the automatic detector over the augmented matrix (dev rows), plus the name guard
    aug = Xd.assign(**{CFG.TARGET: yd})
    leak = detect_leakage(aug, target=CFG.TARGET, columns=list(Xd.columns))
    assert_no_leakage(Xd.columns)

    todo = [(name, k, tr, va) for name in configs for k, (tr, va) in enumerate(folds)
            if not (PARTS / f"{name}_k{k}.json").exists()]
    t0 = time.time()
    print(f"{len(todo)} fold fits to run ({len(configs)} configurations x {len(folds)} folds), 32 workers")

    def job(name, k, tr, va):
        kk, mae, p = fit_fold(configs[name], k, tr, va, Xd, yd)
        (PARTS / f"{name}_k{k}.json").write_text(
            pd.Series({"mae": mae, "oof": p.tolist(), "va": va.tolist()}).to_json(), encoding="utf-8")
        return name, k, mae

    for name, k, mae in Parallel(n_jobs=32, verbose=5)(delayed(job)(*t) for t in todo):
        pass
    print(f"fits done in {time.time() - t0:.0f} s")

    import json
    res = {}
    for name in configs:
        maes = [json.loads((PARTS / f"{name}_k{k}.json").read_text(encoding="utf-8"))["mae"]
                for k in range(len(folds))]
        res[name] = {"fold_mae": maes, "mean": float(np.mean(maes)), "se": se(maes), "n_features": len(configs[name])}
    # OOF predictions of base and whole block (for the determinism check and later use)
    for name in ("base", "whole_block"):
        oof = np.full(len(yd), np.nan)
        for k in range(len(folds)):
            part = json.loads((PARTS / f"{name}_k{k}.json").read_text(encoding="utf-8"))
            oof[np.asarray(part["va"])] = part["oof"]
        pd.DataFrame({"row": dev, "y": yd.to_numpy(), "oof": oof}).to_parquet(OUT / f"track_d_oof_{name}.parquet")

    b = np.asarray(res["base"]["fold_mae"])
    paired = {}
    for name in configs:
        if name == "base":
            continue
        d = b - np.asarray(res[name]["fold_mae"])
        paired[name] = {"mean_improvement": float(d.mean()), "se_paired": se(d),
                        "clears_one_se": bool(d.mean() > se(d)), "folds_improved": int((d > 0).sum())}
    w = paired["whole_block"]
    part_a = json.loads((ROOT / "artifacts/results/conditional_env_time.json").read_text(encoding="utf-8"))
    gb_a = next(r for r in part_a["runs"] if r["name"] == "gradient_boosting")["result"]["fold_scores"]
    det = float(np.max(np.abs(np.asarray(gb_a) - b)))
    out = {
        "preregistration": "artifacts/prediction_v2/preregistration.md section 6",
        "task": "PV performance model (Task 1)", "model": "gradient_boosting, max_depth=3 (base selection, fixed)",
        "folds": "day-blocked 10-fold on dev (splits.cv_folds('conditional'))", "n_dev": len(dev),
        "configurations": {k: v for k, v in configs.items()}, "results": res, "paired_vs_base": paired,
        "decision": {"rule": "block stays only if mean paired improvement > paired SE",
                     "mean_improvement_w": w["mean_improvement"], "se_paired_w": w["se_paired"],
                     "block_stays": w["clears_one_se"],
                     "unpaired_shown_not_decisive": {"diff_of_means": res["base"]["mean"] - res["whole_block"]["mean"],
                                                     "se_base": res["base"]["se"]}},
        "determinism_check": {"part_a_gb_fold_mae": gb_a, "max_abs_diff_w": det, "tolerance_w": 1e-6,
                              "reproduced": det <= 1e-6},
        "leakage": {"detect_leakage_flags": leak, "detector_passed": not leak, "name_guard_passed": True,
                    "columns_checked": list(Xd.columns)},
    }
    save_json(out, "track_d.json")
    print(json.dumps(out["decision"], indent=2), "\nleakage flags:", list(leak), "| determinism diff", det)


if __name__ == "__main__":
    main()
