"""Choose persisted models from CV sidecars without importing the training stack."""

from __future__ import annotations

from functools import lru_cache

from src.registry import site_dir
from src.utils.io import load_json


def promotion_decision(
    incumbent: str, challengers: list[str], site_id: str = None
) -> dict:
    """Promotion gate between persisted model variants (identical CV folds; test set NOT used).

    A challenger replaces the incumbent only if it has a lower mean CV MAE AND a lower MAE
    on a strict majority of the paired CV folds. Among passing challengers the lowest mean
    CV MAE wins. Returns the decision with the evidence.
    """

    def meta(n):
        p = site_dir(site_id) / f"{n}.json"
        return load_json(p) if p.exists() else None

    inc = meta(incumbent)
    if inc is None:
        raise FileNotFoundError(f"incumbent {incumbent} is not trained")
    evidence, passing = {}, []
    for c in challengers:
        m = meta(c)
        if m is None:
            continue
        if not inc["cv_fold_mae"] or len(m["cv_fold_mae"]) != len(inc["cv_fold_mae"]):
            evidence[c] = {
                "promoted_eligible": False,
                "reason": "incomplete paired folds",
            }
            continue
        wins = sum(a < b for a, b in zip(m["cv_fold_mae"], inc["cv_fold_mae"]))
        ok = (
            m["cv_mae_mean"] < inc["cv_mae_mean"] and wins > len(inc["cv_fold_mae"]) / 2
        )
        evidence[c] = {
            "cv_mae": m["cv_mae_mean"],
            "folds_won": wins,
            "n_folds": len(inc["cv_fold_mae"]),
            "promoted_eligible": ok,
        }
        if ok:
            passing.append((m["cv_mae_mean"], c))
    chosen = min(passing)[1] if passing else incumbent
    return {
        "chosen": chosen,
        "incumbent": incumbent,
        "incumbent_cv_mae": inc["cv_mae_mean"],
        "challengers": evidence,
        "rule": "lower mean CV MAE AND wins a strict majority of paired CV folds",
    }


def _cv_best(names: list[str], site_id: str) -> str:
    """Incumbent = ``names[0]``; challengers are promoted only through ``promotion_decision`` (per site)."""
    return promotion_decision(names[0], list(names[1:]), site_id)["chosen"]


ACTIVE_TIMED_CONDITIONAL = "conditional_env_time"


@lru_cache(maxsize=1)
def timed_conditional_model() -> str:
    """The time-aware conditional model used when a timestamp is supplied (non-solar, by decision)."""
    return ACTIVE_TIMED_CONDITIONAL


@lru_cache(maxsize=None)
def forecast_model(horizon: int, site_id: str = None) -> str:
    """``site_id``'s short-horizon forecaster for ``horizon`` (its lags model unless its solar variant was promoted)."""
    return _cv_best([f"forecast_h{horizon}", f"forecast_h{horizon}_solar"], site_id)
