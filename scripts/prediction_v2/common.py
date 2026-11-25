"""Shared helpers for the prediction-v2 pass (pre-registration: artifacts/prediction_v2/preregistration.md).

Nothing here reads the test days except ``final_test.py``, which is guarded by a sentinel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG  # noqa: E402

OUT = ROOT / "artifacts" / "prediction_v2"
OUT.mkdir(parents=True, exist_ok=True)
SENTINEL = OUT / "FINAL_TEST_TOUCHED.json"
SEED = CFG.RANDOM_SEED
ALPHA = CFG.CONFORMAL_ALPHA
P_RATED = 205.0
MIN_CELL = 100                       # section 5: cells below this are "insufficient", never scored
HOURS = tuple(range(6, 19))
CSI_EDGES = (0.40, 0.80)             # overcast < 0.40 <= partly cloudy < 0.80 <= clear
SEASON = {1: "winter", 2: "winter", 3: "pre-monsoon", 4: "pre-monsoon", 5: "pre-monsoon", 6: "monsoon",
          7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "post-monsoon", 11: "post-monsoon", 12: "post-monsoon"}
SIMPLICITY = ("linear", "ridge", "random_forest", "gradient_boosting")


def se(x) -> float:
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def one_se_select(fold_maes: dict[str, list[float]]) -> dict:
    """Section 2: lowest mean inner-fold MAE; the simplest model within one SE of the best wins."""
    means = {k: float(np.mean(v)) for k, v in fold_maes.items()}
    best = min(means, key=means.get)
    bound = means[best] + se(fold_maes[best])
    eligible = [k for k in SIMPLICITY if k in means and means[k] <= bound]
    return {"lowest_mean": best, "one_se_bound": bound, "selected": eligible[0],
            "means": means, "se": {k: se(v) for k, v in fold_maes.items()}}


def save_json(obj, name: str) -> Path:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                 encoding="utf-8")
    return p


def load_json(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def assert_not_touching_test(index, test_index) -> None:
    if len(pd.Index(index).intersection(pd.Index(test_index))):
        raise AssertionError("a dev-only step received test rows")
