"""Persist the pre-registered selected PV performance model (branch only) so the agent's what-if tool can use it.

Random forest on env_time_physics, the selection.json parameters, fitted on all dev rows (the same fit the single
test run scored). Metadata starts from the deployed conditional_env_time sidecar; every model-specific field is
replaced with values from this model's dev out-of-fold data. ``tier2`` is NOT copied: it was measured for the
deployed gradient-boosting model, and day-ahead keeps using that model.

    python scripts/prediction_v2/save_branch_model.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from common import OUT, ROOT, load_json

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.clean import load_clean
from src.config import CFG
from src.features import build_conditional_matrix
from src.models import conformal_quantiles, library_versions, model_registry, regime_mae, save_model
from src.splits import holdout_days

from dev_prepare import parse_params

NAME = "conditional_env_time_physics"


def main() -> None:
    sel = load_json("selection.json")
    m = sel["models"]["performance"]
    fam = m["selection"]["selected"]
    params = parse_params("conditional", 0, fam, m["selection"]["params"])
    df = load_clean()
    dev_idx, _ = holdout_days(df)
    X, y, names = build_conditional_matrix(df, sel["performance_feature_set"])
    dev = X.index.intersection(dev_idx)
    est = clone(model_registry("conditional")[fam][0]()).set_params(**params).fit(X.loc[dev], y.loc[dev])

    cal = pd.read_parquet(OUT / "calibration_performance.parquet")
    base = json.loads((CFG.MODELS_DIR / CFG.FROZEN_EVALUATION_SITE_ID / "conditional_env_time.json").read_text(encoding="utf-8"))
    final = load_json("final_test.json")["tasks"]["performance"]
    folds = m["selection"]["candidates"][fam]["fold_mae"]
    Xd = X.loc[dev]
    meta = {k: v for k, v in base.items() if k != "tier2"}
    meta.update({
        "model_name": fam, "model_version": "2.0.0-branch", "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_set": sel["performance_feature_set"], "features": names,
        "best_params": {k: str(v) for k, v in params.items()},
        "feature_ranges": {c: {"min": float(Xd[c].min()), "max": float(Xd[c].max())} for c in names},
        "validation_mae_by_regime": regime_mae(cal["y"].to_numpy(), cal["pred"].to_numpy(), cal["gt_origin"].to_numpy()),
        "cv_fold_mae": folds, "cv_mae_mean": float(np.mean(folds)), "cv_mae_std": float(np.std(folds)),
        "conformal": {"alpha": CFG.CONFORMAL_ALPHA,
                      "method": "split conformal on out-of-fold CV residuals, Mondrian by Gt regime (fallback when no "
                                "context); context-aware KNN interval in force when a timestamp is given "
                                "(prediction v2, src/interval_runtime.py)",
                      "half_width_by_regime": conformal_quantiles(cal["y"].to_numpy(), cal["pred"].to_numpy(),
                                                                  cal["gt_origin"].to_numpy()),
                      "test_coverage": {"split_marginal": final["coverage"]["split"]["marginal_picp"],
                                        "context_aware_marginal": final["coverage"]["context_aware"]["marginal_picp"]}},
        "test_metrics": {"mae": final["test_mae"], "n_test": final["n_test"],
                         "note": "from the single prediction-v2 test run (artifacts/prediction_v2/final_test.json)"},
        "library_versions": library_versions(), "random_seed": CFG.RANDOM_SEED,
        "selection_rule": "pre-registered 1-SE rule (artifacts/prediction_v2/preregistration.md section 2)",
        "branch_only": "prediction-v2; post-evaluation, not part of the graded run",
        "tier2": None,
    })
    save_model(est, meta, NAME)
    print("saved", NAME, fam, params, "features", len(names))


if __name__ == "__main__":
    main()
