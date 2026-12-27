"""Section 12 — model zoo, grid search inside CV (scheme per task, CFG.CV_SCHEME_BY_TASK), persistence.

Generic over task: ``compare_models`` takes design matrices + CV folds and is
reused by Task 1, the PV performance model (code name: conditional), and Task 2, the PV power
forecast (code name: forecast). The two are never mixed in one table: Task 1's reference is the physical
model chain, Task 2's is CP (prediction v2).
"""
from __future__ import annotations

import copy
import importlib
import json
import platform
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CFG
from src.contracts import EvaluationResult
from src.evaluate import evaluate, gt_regime_label, regression_metrics
from src.features import assert_no_leakage
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, WIND_SPEED
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

# Limit histogram workers for interactive uploads without changing batch training or other sessions.
BOOSTING_JOBS = ContextVar("boosting_jobs", default=-1)

TREE_MODELS = ("random_forest", "gradient_boosting", "xgboost", "lightgbm")
SIMPLE_MODELS = ("mean", "linear", "ridge", "lasso")


# --------------------------------------------------------------------------- MLP
class ChronoEarlyStoppingMLP(BaseEstimator, RegressorMixin):
    """MLP with early stopping on the chronologically LAST ``val_frac`` of the training rows.

    sklearn's built-in ``early_stopping`` holds out a *random* subset, which
    violates RULE 4 on a time series; this wrapper never shuffles the split.
    Inputs and target are standardised inside the estimator.
    """

    def __init__(self, hidden_layer_sizes: tuple = (64, 32), alpha: float = 1e-4,
                 learning_rate_init: float = 1e-3, batch_size: int = 256, max_epochs: int = 150,
                 patience: int = 15, val_frac: float = 0.1, random_state: int = CFG.RANDOM_SEED):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n_val = max(1, int(len(X) * self.val_frac))
        Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        self.x_scaler_ = StandardScaler().fit(Xtr)
        self.y_mean_, self.y_std_ = float(ytr.mean()), float(ytr.std() or 1.0)
        Xtr_s, Xva_s = self.x_scaler_.transform(Xtr), self.x_scaler_.transform(Xva)
        ytr_s = (ytr - self.y_mean_) / self.y_std_
        net = MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                           learning_rate_init=self.learning_rate_init, batch_size=self.batch_size,
                           random_state=self.random_state)
        best, best_mae, wait = None, np.inf, 0
        for epoch in range(self.max_epochs):
            net.partial_fit(Xtr_s, ytr_s)
            mae = float(np.abs(net.predict(Xva_s) * self.y_std_ + self.y_mean_ - yva).mean())
            if mae < best_mae - 1e-4:
                best, best_mae, wait, self.best_epoch_ = copy.deepcopy(net), mae, 0, epoch + 1
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_ = best
        self.val_mae_ = best_mae
        return self

    def predict(self, X):
        return self.net_.predict(self.x_scaler_.transform(np.asarray(X, float))) * self.y_std_ + self.y_mean_


# --------------------------------------------------------------------------- deterministic forest
class DeterministicRandomForest(RandomForestRegressor):
    """``RandomForestRegressor`` whose prediction is bit-for-bit reproducible.

    sklearn's parallel ``predict`` adds each tree's output into a shared buffer as threads finish,
    so the floating-point summation order — and the last bit of every prediction — changes from run
    to run (measured: up to ~5e-15 W). Fitting is already deterministic for a fixed
    ``random_state``. Here every tree still predicts in parallel, but the outputs are collected IN
    TREE ORDER and averaged in that fixed order. Same model, same values to ~1e-13; now identical
    across runs (project rule: the whole system is deterministic given the same inputs).
    Small prediction batches use a serial tree pass to avoid thread-pool overhead.
    """

    def predict(self, X):
        from joblib import Parallel, delayed
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self)
        X = self._validate_X_predict(X)
        if len(X) <= 32:
            # Single-row forecast calls are cheaper without a thread-pool dispatch.
            # Preserve tree order and the same averaging operation for identical values.
            preds = [tree.predict(X, check_input=False) for tree in self.estimators_]
        else:
            preds = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(tree.predict)(X, check_input=False) for tree in self.estimators_)   # returned in order
        out = np.zeros(preds[0].shape, dtype=np.float64)
        for pr in preds:                                                                  # fixed summation order
            out += pr
        return out / len(preds)


# --------------------------------------------------------------------------- persistence
class PersistenceRegressor(BaseEstimator, RegressorMixin):
    """Forecast baseline ``Pmax(t+h) = Pmax(t)``. Fitting learns nothing."""

    def __init__(self, column: str = "pmax_lag0"):
        self.column = column

    def fit(self, X, y=None):
        if self.column not in X.columns:
            raise ValueError(f"persistence needs column {self.column!r}")
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.asarray(X[self.column], float)


class _ProfileTable(BaseEstimator, RegressorMixin):
    """Quantile profile Q_q(tod, month) of Pmax learned ONLY from the rows passed to ``fit``.

    ``fit`` runs once per CV fold on that fold's training rows (and once on all dev
    rows for the final score), so the profile is never computed globally. Cells are
    the 10-minute time-of-day grid x calendar month of the TARGET time. With
    ``smooth_bins`` > 1 each month's profile is smoothed by a centred rolling median
    over that many adjacent time-of-day bins (on the full 10-min grid, so only true
    neighbours are combined).

    Lookup order: exact cell -> same tod in the nearest training month (circular
    month distance; a CV validation month is by construction absent from its
    training months) -> same tod pooled over all training months -> missing.
    Counts are kept in ``diagnostics_`` after every ``predict``.
    """

    def __init__(self, horizon_minutes: int = 0, quantile: float = 0.5, smooth_bins: int = 1):
        self.horizon_minutes = horizon_minutes
        self.quantile = quantile
        self.smooth_bins = smooth_bins

    def _smooth(self, s: pd.Series) -> pd.Series:
        if self.smooth_bins <= 1 or s.empty:
            return s
        grid = np.arange(s.index.min(), s.index.max() + 1, CFG.SAMPLING_MINUTES)
        full = s.reindex(grid)
        sm = full.rolling(self.smooth_bins, center=True, min_periods=1).median()
        return sm.loc[s.index]

    def fit(self, X, y):
        from src.features import decode_target_calendar
        tod, month = decode_target_calendar(X)
        d = pd.DataFrame({"tod": tod, "month": month, "y": np.asarray(y, float)})
        q = self.quantile
        cell: dict = {}
        for m, g in d.groupby("month"):
            prof = self._smooth(g.groupby("tod")["y"].quantile(q).sort_index())
            cell.update({(int(m), int(t)): float(v) for t, v in prof.items()})
        self.cell_ = cell
        pooled = self._smooth(d.groupby("tod")["y"].quantile(q).sort_index())
        self.pooled_ = {int(t): float(v) for t, v in pooled.items()}
        self.months_ = np.array(sorted(d["month"].unique()))
        self.global_value_ = float(d["y"].quantile(q))
        return self

    def _nearest_months(self, m: int) -> list[int]:
        dist = np.minimum(np.abs(self.months_ - m), 12 - np.abs(self.months_ - m))
        return [int(x) for x in self.months_[np.argsort(dist, kind="stable")]]

    def lookup(self, month: np.ndarray, tod: np.ndarray, counts: dict) -> np.ndarray:
        out = np.full(len(month), np.nan)
        for i, (m, t) in enumerate(zip(month, tod)):
            if (m, t) in self.cell_:
                out[i] = self.cell_[(m, t)]
                counts["exact_cell"] += 1
                continue
            for mm in self._nearest_months(m):
                if (mm, t) in self.cell_:
                    out[i] = self.cell_[(mm, t)]
                    counts["nearest_month"] += 1
                    break
            else:
                if t in self.pooled_:
                    out[i] = self.pooled_[t]
                    counts["pooled_tod"] += 1
                else:
                    counts["missing"] += 1
        return out

    @staticmethod
    def _new_counts() -> dict:
        return {"exact_cell": 0, "nearest_month": 0, "pooled_tod": 0, "missing": 0}


class ClimatologyBaseline(_ProfileTable):
    """``P_hat(t+h) = C(tod(t+h), month)``, C = median profile — ignores current conditions."""

    def __init__(self, horizon_minutes: int = 0, quantile: float = 0.5, smooth_bins: int = 1):
        super().__init__(horizon_minutes, quantile, smooth_bins)

    def predict(self, X):
        from src.features import decode_target_calendar
        tod, month = decode_target_calendar(X)
        counts = self._new_counts()
        pred = self.lookup(month, tod, counts)
        miss = np.isnan(pred)
        pred[miss] = self.global_value_
        self.diagnostics_ = {"n": len(pred), "lookup": counts, "global_fallback": int(miss.sum())}
        return pred


class ClearSkyIndexPersistence(_ProfileTable):
    """Clear-sky-index persistence with an empirical clear-sky envelope.

    ``E(tod, month)`` = high quantile (default 90th) of Pmax per training cell,
    smoothed over 3 adjacent 10-min bins: the upper envelope of observed output
    approximates the clear-sky curve without needing the site latitude.

        CSI(t) = P(t) / E(tod(t), month);   P_hat(t+h) = CSI(t) * E(tod(t+h), month)

    When E(tod(t)) is missing or below ``CFG.CLIM_MIN_DENOMINATOR_W`` the row falls
    back to plain persistence; the count is in ``diagnostics_``.
    """

    def __init__(self, horizon_minutes: int = 0, quantile: float = 0.90, smooth_bins: int = 3):
        super().__init__(horizon_minutes, quantile, smooth_bins)

    def predict(self, X):
        from src.features import decode_target_calendar
        tod_t, month = decode_target_calendar(X)
        tod_o = (tod_t - self.horizon_minutes) % CFG.MINUTES_PER_DAY
        c_num, c_den = self._new_counts(), self._new_counts()
        e_target = self.lookup(month, tod_t, c_num)
        e_origin = self.lookup(month, tod_o, c_den)
        p0 = np.asarray(X["pmax_lag0"], float)
        bad = ~np.isfinite(e_target) | ~np.isfinite(e_origin) | (e_origin < CFG.CLIM_MIN_DENOMINATOR_W)
        csi = np.divide(p0, e_origin, out=np.ones_like(p0), where=~bad)
        pred = np.where(bad, p0, csi * np.nan_to_num(e_target))
        self.diagnostics_ = {"n": len(pred), "denominator_fallback_to_persistence": int(bad.sum()),
                             "lookup_numerator": c_num, "lookup_denominator": c_den}
        return pred


CSI_NAME = "csi_persistence"
SIMPLE_BASELINES = ("persistence", CSI_NAME, "climatology")       # skill reference pool
BASELINE_MODELS = ("mean",) + SIMPLE_BASELINES


# --------------------------------------------------------------------------- registry
def _optional(module: str) -> Any | None:
    try:
        return importlib.import_module(module)
    except Exception as exc:  # pragma: no cover - environment dependent
        log.warning("Optional library %s unavailable (%s) — model skipped", module, exc)
        return None


def model_registry(task: str = "conditional", horizon_minutes: int = 0
                   ) -> dict[str, tuple[Callable[[], Any], dict]]:
    """Return ``{name: (factory, param_grid)}``. Same fitted zoo for both tasks; the
    PV power forecast adds three baselines (plain persistence, clear-sky-index persistence,
    climatology). Baselines are scored on identical folds but never selected.

    Grids are deliberately small (light search, Section 12.2).
    """
    seed = CFG.RANDOM_SEED
    reg: dict[str, tuple[Callable[[], Any], dict]] = {
        "mean": (lambda: DummyRegressor(strategy="mean"), {}),
    }
    if task == "forecast":
        reg["persistence"] = (lambda: PersistenceRegressor(), {})
        reg[CSI_NAME] = (lambda: ClearSkyIndexPersistence(horizon_minutes),
                         {"quantile": [0.90, 0.95]})          # envelope quantile chosen by CV
        reg["climatology"] = (lambda: ClimatologyBaseline(horizon_minutes), {})
    reg |= {
        "linear": (lambda: LinearRegression(), {}),
        "ridge": (lambda: make_pipeline(StandardScaler(), Ridge()),
                  {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "lasso": (lambda: make_pipeline(StandardScaler(), Lasso(max_iter=50_000)),
                  {"lasso__alpha": [0.01, 0.1, 1.0]}),
        "random_forest": (lambda: DeterministicRandomForest(n_estimators=200, n_jobs=-1, random_state=seed),
                          {"max_depth": [None, 14], "min_samples_leaf": [2, 8]}),
        "gradient_boosting": (lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                                subsample=0.8, random_state=seed),
                              {"max_depth": [3, 5]}),
    }
    jobs = BOOSTING_JOBS.get()
    xgb = _optional("xgboost")
    if xgb is not None:
        reg["xgboost"] = (lambda: xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, subsample=0.8,
                                                   colsample_bytree=0.8, tree_method="hist",
                                                   n_jobs=jobs, random_state=seed),
                          {"max_depth": [4, 6]})
    lgb = _optional("lightgbm")
    if lgb is not None:
        reg["lightgbm"] = (lambda: lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, subsample=0.8,
                                                     subsample_freq=1, colsample_bytree=0.8,
                                                     random_state=seed, n_jobs=jobs, verbose=-1),
                           {"num_leaves": [15, 31]})
    reg["mlp"] = (lambda: ChronoEarlyStoppingMLP(random_state=seed),
                  {"hidden_layer_sizes": [(64, 32), (128, 64)], "alpha": [1e-4, 1e-3]})
    return reg


def search_space(task: str = "conditional") -> dict[str, dict]:
    """The grid searched for every fitted model (for the report)."""
    return {k: {p: [str(v) for v in vals] for p, vals in g.items()}
            for k, (_, g) in model_registry(task).items() if k not in BASELINE_MODELS}


# --------------------------------------------------------------------------- CV
@dataclass
class ModelRun:
    """Everything produced for one model on one task."""
    name: str
    best_params: dict
    cv_fold_mae: list
    oof_pred: np.ndarray            # dev-length, NaN where the row was never validated
    test_pred: np.ndarray
    estimator: Any
    fit_seconds: float
    result: EvaluationResult | None = None
    extras: dict = field(default_factory=dict)

    @property
    def cv_mae(self) -> float:
        return float(np.mean(self.cv_fold_mae))

    @property
    def cv_std(self) -> float:
        return float(np.std(self.cv_fold_mae))


class EmptyTrainingSet(ValueError):
    """Zero rows or zero features would reach an estimator. Raised BEFORE sklearn sees them, naming the real condition
    ("0 rows after cleaning, last stage to remove rows was X", "0 features after dropping Y"), never sklearn's
    "at least one array or dtype is required". A data condition (a ValueError): the model ladder falls to the physics
    chain with this reason."""


def require_rows(tag: str, stages: list[tuple[str, int]]) -> None:
    """``stages``: [(stage name, rows remaining after it)], in order. Raise at the first stage that leaves 0 rows."""
    prev_name, prev_n = None, None
    for name, n in stages:
        if n == 0:
            came = (f" (from {prev_n:,} rows after {prev_name})" if prev_name is not None else "")
            raise EmptyTrainingSet(f"{tag}: 0 rows after {name}{came}; the last stage to remove rows was {name}. "
                                   "Row counts by stage: " + ", ".join(f"{s} {k:,}" for s, k in stages))
        prev_name, prev_n = name, n


def require_features(tag: str, names: list[str], dropped: dict[str, list[str]]) -> None:
    """``dropped``: {why: [columns]}. Raise when no feature is left, naming what was dropped and why."""
    if names:
        return
    why = "; ".join(f"{k}: {', '.join(v)}" for k, v in dropped.items() if v) or "nothing was dropped explicitly"
    raise EmptyTrainingSet(f"{tag}: 0 features after dropping {why}")


def _fit(est: Any, X: pd.DataFrame, y: pd.Series) -> Any:
    assert_no_leakage(X.columns)          # training-path guard (raises, not assert)
    if X.shape[0] == 0 or X.shape[1] == 0 or len(y) == 0:          # last line of defence: never let sklearn raise
        raise EmptyTrainingSet(f"an estimator would be fitted on {X.shape[0]} rows x {X.shape[1]} features "
                               f"(columns: {list(X.columns)})")
    return est.fit(X, y)


def grid_search_cv(factory: Callable[[], Any], grid: dict, X: pd.DataFrame, y: pd.Series,
                   folds: list[tuple[np.ndarray, np.ndarray]]
                   ) -> tuple[dict, list[float], np.ndarray, list, list]:
    """Evaluate every grid point on identical CV folds; pick lowest mean MAE.

    A fresh estimator is cloned and fitted per fold, so anything learned in ``fit``
    (including the baselines' climatology table) comes from that fold's training rows only.

    Returns:
        ``(best_params, fold_maes_of_best, oof_predictions_of_best, fold_diagnostics_of_best,
        cv_mae_of_every_grid_point)``.
    """
    best: tuple[float, dict, list, np.ndarray, list] | None = None
    grid_scores: list[dict] = []
    for params in ParameterGrid(grid) if grid else [{}]:
        oof = np.full(len(X), np.nan)
        maes, diags = [], []
        for tr, va in folds:
            est = _fit(clone(factory()).set_params(**params), X.iloc[tr], y.iloc[tr])
            oof[va] = est.predict(X.iloc[va])
            maes.append(float(np.abs(oof[va] - y.iloc[va].to_numpy()).mean()))
            if hasattr(est, "diagnostics_"):
                diags.append({"train_months": [int(m) for m in getattr(est, "months_", [])],
                              **est.diagnostics_})
        score = float(np.mean(maes))
        grid_scores.append({"params": {k: str(v) for k, v in params.items()}, "cv_mae": score})
        log.info("    %s -> CV MAE %.3f", params or "(no params)", score)
        if best is None or score < best[0]:
            best = (score, params, maes, oof, diags)
    assert best is not None
    return best[1], best[2], best[3], best[4], grid_scores


def compare_models(X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, y_test: pd.Series,
                   folds: list[tuple[np.ndarray, np.ndarray]], ctx_test: pd.DataFrame,
                   task: str = "conditional", temp_edges: list[float] | None = None,
                   horizon_minutes: int = 0) -> list[ModelRun]:
    """Grid-search every model inside CV, refit on all dev rows, score the held-out test days.

    Returns:
        One ``ModelRun`` per model, each with its test ``EvaluationResult``.
    """
    assert_no_leakage(X_dev.columns)
    assert_no_leakage(X_test.columns)
    if list(X_dev.columns) != list(X_test.columns):
        raise ValueError("dev/test feature columns differ")
    runs: list[ModelRun] = []
    for name, (factory, grid) in model_registry(task, horizon_minutes).items():
        log.info("[%s] model %s", task, name)
        params, fold_maes, oof, cv_diags, grid_scores = grid_search_cv(factory, grid, X_dev, y_dev, folds)
        t0 = time.perf_counter()
        est = _fit(clone(factory()).set_params(**params), X_dev, y_dev)
        secs = time.perf_counter() - t0
        pred = np.asarray(est.predict(X_test), float)
        res = evaluate(name, y_test.to_numpy(), pred, ctx_test, fold_scores=fold_maes,
                       train_seconds=secs, temp_edges=temp_edges)
        log.info("[%s] %s: CV MAE %.3f ± %.3f | test MAE %.3f R2 %.4f", task, name,
                 np.mean(fold_maes), np.std(fold_maes), res.mae, res.r2)
        extras = {"cv_diagnostics": cv_diags, "test_diagnostics": getattr(est, "diagnostics_", None),
                  "grid_scores": grid_scores} if cv_diags else {}
        runs.append(ModelRun(name, params, fold_maes, oof, pred, est, secs, res, extras))
    return runs


# --------------------------------------------------------------------------- reliability
def regime_mae(y: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Validation MAE per irradiance regime plus ``"global"`` (rows with NaN pred ignored)."""
    m = ~np.isnan(pred)
    y, pred, gt = np.asarray(y)[m], np.asarray(pred)[m], np.asarray(gt)[m]
    lab = gt_regime_label(gt).to_numpy()
    out = {"global": regression_metrics(y, pred)["mae"]}
    for r in np.unique(lab):
        out[r] = regression_metrics(y[lab == r], pred[lab == r])["mae"]
    return out


def conformal_quantiles(y: np.ndarray, pred: np.ndarray, gt: np.ndarray,
                        alpha: float = CFG.CONFORMAL_ALPHA) -> dict[str, float]:
    """Split-conformal |residual| quantiles from validation (out-of-fold) predictions.

    Mondrian by irradiance regime (error grows with Gt) plus a ``"global"`` fallback.
    Uses the finite-sample level ``ceil((n+1)(1-alpha))/n``.
    """
    m = ~np.isnan(pred)
    res = np.abs(np.asarray(pred)[m] - np.asarray(y)[m])
    lab = gt_regime_label(np.asarray(gt)[m]).to_numpy()

    def q(r: np.ndarray) -> float:
        n = len(r)
        return float(np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)))

    out = {"global": q(res)}
    for r in np.unique(lab):
        out[r] = q(res[lab == r])
    return out


def conformal_by_regime(y: np.ndarray, pred: np.ndarray, gt: np.ndarray,
                        alpha: float = CFG.CONFORMAL_ALPHA) -> tuple[dict, dict]:
    """``conformal_quantiles`` without its silent cap: a regime whose calibration count n is below (1 - alpha) / alpha
    has no finite ceil((n+1)(1-alpha))-th score, so its half-width is ``None`` (no valid interval: A7) instead of the
    largest residual. Returns (half-widths, calibration rows per regime). For an unweighted split interval the
    effective sample of a regime IS its count, so the count is what the A7 rule reads."""
    m = ~np.isnan(pred)
    res = np.abs(np.asarray(pred)[m] - np.asarray(y)[m])
    lab = gt_regime_label(np.asarray(gt)[m]).to_numpy()

    def q(r: np.ndarray) -> float | None:
        n = len(r)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        return float(np.quantile(r, k / n)) if 0 < k <= n else None      # conformal_quantiles' own level

    halves, counts = {"global": q(res)}, {"global": int(len(res))}
    for r in np.unique(lab):
        halves[r], counts[r] = q(res[lab == r]), int((lab == r).sum())
    return halves, counts


def interval_coverage(y: np.ndarray, pred: np.ndarray, gt: np.ndarray, qs: dict[str, float]) -> dict:
    """Empirical coverage and mean width of the regime-wise conformal interval, over the rows that HAVE a valid
    interval (a regime without one is counted, not scored as covered)."""
    half = np.array([qs.get(r, qs["global"]) for r in gt_regime_label(gt)], dtype=object)
    ok = np.array([h is not None for h in half], bool)
    h = half[ok].astype(float)
    inside = np.abs(np.asarray(y)[ok] - np.asarray(pred)[ok]) <= h
    out = {"coverage": float(inside.mean()) if ok.any() else None,
           "mean_width": float(2 * h.mean()) if ok.any() else None, "target": 1 - CFG.CONFORMAL_ALPHA}
    if not ok.all():
        out["rows_without_valid_interval"] = int((~ok).sum())
    return out


def mahalanobis_reference(X: pd.DataFrame, cols: tuple[str, ...] = CFG.FEATURE_POOL) -> dict | None:
    """Mean / inverse covariance of the base environmental features present + distance threshold.

    A reduced input set is normal (an irradiance-only dataset): with ONE feature the covariance is a 1 x 1 matrix
    (``np.cov`` returns a 0-d scalar, so it is kept 2-D) and the distance is |x - mean| / sd. With NO environmental
    feature there is nothing multivariate to check: None (``src.predict`` skips the check)."""
    cols = tuple(c for c in cols if c in X.columns)
    if not cols or not len(X):
        return None
    A = X[list(cols)].to_numpy(float)
    mu = A.mean(axis=0)
    inv = np.linalg.pinv(np.atleast_2d(np.cov(A, rowvar=False)))
    d = np.sqrt(np.einsum("ij,jk,ik->i", A - mu, inv, A - mu))
    return {"features": list(cols), "mean": mu.tolist(), "cov_inv": inv.tolist(),
            "threshold": float(np.quantile(d, CFG.MAHALANOBIS_QUANTILE)),
            "quantile": CFG.MAHALANOBIS_QUANTILE}


# --------------------------------------------------------------------------- persistence
def library_versions() -> dict[str, str]:
    """Versions of every library that touches the model."""
    out = {"python": platform.python_version()}
    for m in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "joblib"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:
            out[m] = "unavailable"
    return out


def save_model(model: Any, metadata: dict, name: str, site_id: str) -> Path:
    """Persist ``model`` (joblib) and ``metadata`` (sidecar JSON) under ``site_id``'s registry directory."""
    from src.registry import site_dir
    from src.utils.io import save_json
    d = site_dir(site_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.joblib"
    joblib.dump(model, path)
    save_json(metadata, d / f"{name}.json")
    log.info("Saved model %s (+ sidecar JSON)", path)
    return path


def model_paths(name: str, site_id: str) -> tuple[Path, Path]:
    """(joblib, sidecar) paths for ``name`` at ``site_id`` (artifacts/sites/<site_id>/). No other site is searched."""
    from src.registry import site_dir
    d = site_dir(site_id)
    return d / f"{name}.joblib", d / f"{name}.json"


def load_model(name: str, site_id: str) -> tuple[Any, dict]:
    """Load ``site_id``'s persisted model and its sidecar metadata."""
    mp, jp = model_paths(name, site_id)
    model = joblib.load(mp)
    meta = json.loads(jp.read_text(encoding="utf-8"))
    return model, meta


def build_metadata(run: ModelRun, *, task: str, feature_set: str, horizon: int,
                   features: list[str], X_train: pd.DataFrame, y_dev: pd.Series, gt_dev: np.ndarray,
                   conformal: dict, coverage: dict, extra: dict | None = None) -> dict:
    """Assemble the sidecar JSON required by Section 12.3.

    ``validity_domain`` (in ``extra``) replaces the old hardcoded ``gt_domain_min``: per-feature
    min/max of the site's trainable rows (what the model has SEEN); physical bounds stay constants.
    """
    return {
        "model_name": run.name, "model_version": CFG.MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_family": task, "feature_set": feature_set, "horizon_minutes": horizon,
        "target": CFG.TARGET, "features": features, "best_params": {k: str(v) for k, v in run.best_params.items()},
        "feature_ranges": {c: {"min": float(X_train[c].min()), "max": float(X_train[c].max())}
                           for c in X_train.columns},
        "validation_mae_by_regime": regime_mae(y_dev.to_numpy(), run.oof_pred, gt_dev),
        "cv_fold_mae": run.cv_fold_mae, "cv_mae_mean": run.cv_mae, "cv_mae_std": run.cv_std,
        "conformal": {"alpha": CFG.CONFORMAL_ALPHA, "method": "split conformal on out-of-fold CV residuals, Mondrian by Gt regime",
                      "half_width_by_regime": conformal, "test_coverage": coverage},
        "test_metrics": {"mae": run.result.mae, "rmse": run.result.rmse, "r2": run.result.r2,
                         "mape": run.result.mape, "n": run.result.n_test} if run.result else None,
        "library_versions": library_versions(),
        "random_seed": CFG.RANDOM_SEED,
        **(extra or {}),
    }


# --------------------------------------------------------------------------- Task A orchestration
# the frozen evaluation's own result summaries (its reports and Phase 4-7 scripts read them): in that site's namespace
RESULTS_DIR = CFG.MODELS_DIR / CFG.FROZEN_EVALUATION_SITE_ID / "results"


def _simple_model_statement(runs: list[ModelRun]) -> dict:
    """Quantify how close the best simple (linear-family) model is to the best model on test MAE."""
    best = min(runs, key=lambda r: r.result.mae)
    simple = [r for r in runs if r.name in SIMPLE_MODELS and r.name != "mean"]
    s = min(simple, key=lambda r: r.result.mae)
    gap = 100 * (s.result.mae / best.result.mae - 1)
    return {"best_model": best.name, "best_simple_model": s.name, "gap_pct": gap,
            "within_threshold": gap <= CFG.SIMPLE_MODEL_GAP_PCT, "threshold_pct": CFG.SIMPLE_MODEL_GAP_PCT}


def _importance(run: ModelRun, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Permutation importance on held-out days plus normalised built-in importance."""
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(run.estimator, X_test, y_test, scoring="neg_mean_absolute_error",
                                n_repeats=5, random_state=CFG.RANDOM_SEED, n_jobs=1)
    imp = getattr(run.estimator, "feature_importances_", None)
    if imp is not None:
        imp = np.asarray(imp, float) / np.sum(imp)
    return {"model": run.name, "features": list(X_test.columns),
            "permutation_mean": pi.importances_mean.tolist(), "permutation_std": pi.importances_std.tolist(),
            "impurity": None if imp is None else imp.tolist()}


def train_and_compare(df: pd.DataFrame, task: str = "conditional", feature_set: str = "env_time",
                      horizon_minutes: int = 0, site_id: str = None, excluded: tuple[str, ...] = (),
                      limits: dict | None = None, model_version: str | None = None,
                      quality: dict | None = None) -> dict:
    """Train/compare the whole zoo on identical splits; persist the CV-selected best.

    ``quality`` (``src.quality.base_record``, from the ingestion graph): what happened to the record before any model
    saw it. Completed with this model's own rows, inputs, domain and calibration (``src.quality.model_record``) and
    stored in the sidecar and the summary. An irradiance regime whose daylight rows were mostly excluded is outside the
    validity domain (``domain_exclusions``). Calibration is per regime on clean rows only: a regime with fewer than
    (1 - alpha) / alpha of them has no valid interval (``conformal_by_regime``).

    ``model_version`` stamps the saved sidecar (a retrain passes a new one; default CFG.MODEL_VERSION). Rows already
    archived under the previous version keep it: history is never rewritten.

    ``task="conditional"`` uses ``feature_set``; ``task="forecast"`` uses
    ``horizon_minutes`` (one model per horizon). Selection rule: lowest mean CV
    MAE (the test set is never used to choose).

    ``excluded``: canonical columns excluded as detected leakage for this dataset
    (``ColumnMapping.excluded_canonical``). Absent optional inputs reduce the feature set
    automatically; both are recorded in the metadata. ``limits``: ``clean.cleaning_limits`` of the
    site (power bounds used to clip predictions; default: the 2010 module).

    ``site_id`` selects the registry entry the model is saved under (default: the 2010 site).
    For any other site the training ranges, regime errors and intervals come from THAT site's
    data, the diagnostic figures (tracked, 2010-only) are not redrawn, and the summary goes to
    ``artifacts/sites/<site_id>/results/``.

    Returns:
        A JSON-serialisable summary (also written to the site's results directory).
    """
    from src.registry import results_dir, site_geometry_or_none, site_metadata
    from src import evaluate as E
    from src.features import (FORECAST_FEATURE_SETS, MAX_LOOKBACK_MIN, build_conditional_matrix,
                              build_forecast_matrix, evaluation_context, forecast_context)
    from src.splits import assert_disjoint, assert_no_lag_overlap, cv_folds, holdout_days
    from src.utils.io import save_json
    from src.validate import derived_domain

    dev_idx, test_idx = holdout_days(df)          # identical whole-day hold-out for both tasks
    if task == "conditional":
        X, y, names = build_conditional_matrix(df, feature_set, excluded, site=site_geometry_or_none(site_id))
        ctx = evaluation_context(df)
        tag, maha_cols = f"{task}_{feature_set}", CFG.FEATURE_POOL
    elif task == "forecast":
        feature_set = feature_set if feature_set in FORECAST_FEATURE_SETS else "lags"
        X, y, names = build_forecast_matrix(df, horizon_minutes, feature_set, excluded,
                                            site=site_geometry_or_none(site_id))
        ctx = forecast_context(df, horizon_minutes)
        suffix = "" if feature_set == "lags" else "_solar"
        tag, maha_cols = f"{task}_h{horizon_minutes}{suffix}", ("gt_lag0", MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)
    else:
        raise ValueError(f"unknown task {task!r}")
    # Zero rows or zero features never reach sklearn: say which stage emptied it (src.models.EmptyTrainingSet)
    where = f"{site_id or 'site'} {tag}"
    all_nan = [c for c in X.columns if len(X) and X[c].isna().all()]
    require_features(where, [c for c in names if c not in all_nan], {
        "excluded as leakage": [c for c in excluded if c in CFG.FEATURE_POOL],
        "absent from the file": [c for c in CFG.FEATURE_POOL if c not in df.columns],
        "entirely missing after cleaning": all_nan})
    stages = [("cleaning (rows in the cleaned record)", len(df))]
    if "is_trainable" in df:
        stages.append(("the quality flags (is_trainable)", int(df["is_trainable"].sum())))
    stages.append(("building the design matrix", len(X)))
    # A row missing one of this feature set's inputs (a sentinel nulled, a gap longer than one step: never imputed)
    # cannot be fitted by every model of the zoo; it leaves this feature set's training and test, counted.
    incomplete = X.index[X.isna().any(axis=1)]
    if len(incomplete):
        log.info("[%s] %d rows missing an input of '%s' excluded", task, len(incomplete), feature_set)
        worst = X.isna().sum().sort_values(ascending=False)
        X, y = X.drop(index=incomplete), y.drop(index=incomplete)
        stages.append(("dropping rows missing an input (" + ", ".join(f"{c} {n:,}" for c, n in worst.items() if n)
                       + ")", len(X)))
    dev, test = X.index.intersection(dev_idx), X.index.intersection(test_idx)
    stages += [("the whole-day hold-out split (development rows)", len(dev)), ("the hold-out days (test rows)",
                                                                              len(test))]
    log.info("%s: %d rows x %d features; rows by stage %s", where, len(X), len(names), stages)
    require_rows(where, stages)
    assert_disjoint(dev, test)
    assert_no_lag_overlap(df, dev, test, MAX_LOOKBACK_MIN + horizon_minutes)
    X_dev, y_dev, X_test, y_test = X.loc[dev], y.loc[dev], X.loc[test], y.loc[test]
    ctx_dev, ctx_test = ctx.loc[dev], ctx.loc[test]
    temp_edges = (list(np.nanquantile(ctx_dev[MODULE_TEMP], [0.25, 0.5, 0.75])) if MODULE_TEMP in ctx_dev
                  else None)
    cv_scheme = CFG.CV_SCHEME_BY_TASK[task]
    folds = cv_folds(task, ctx_dev)
    if cv_scheme == "expanding_window":
        fold_info = [{"val_month": int(ctx_dev[CFG.TIME_COL].dt.month.iloc[va[0]]),
                      "label": f"m{int(ctx_dev[CFG.TIME_COL].dt.month.iloc[va[0]])}", "n_train": len(tr),
                      "n_val": len(va)} for tr, va in folds]
    else:
        fold_info = [{"label": f"k{i + 1}", "n_val_days": int(ctx_dev[CFG.TIME_COL].iloc[va].dt.normalize().nunique()),
                      "n_train": len(tr), "n_val": len(va)} for i, (tr, va) in enumerate(folds)]
    log.info("%s: %d features, dev=%d test=%d, %d folds", tag, len(names),
             len(dev), len(test), len(folds))

    runs = compare_models(X_dev, y_dev, X_test, y_test, folds, ctx_test, task, temp_edges, horizon_minutes)
    best = min((r for r in runs if r.name not in BASELINE_MODELS), key=lambda r: r.cv_mae)
    gt_dev = ctx_dev[IRRADIANCE].to_numpy()
    qs, n_cal = conformal_by_regime(y_dev.to_numpy(), best.oof_pred, gt_dev)
    cov = interval_coverage(y_test.to_numpy(), best.test_pred, ctx_test[IRRADIANCE].to_numpy(), qs)
    from src.registry import _sid
    _sid(site_id)                                    # a site must be named: there is no default
    # the diagnostic figures under artifacts/sites/<frozen>/figures are tracked artifacts of the frozen evaluation
    draws_frozen_figures = site_id == CFG.FROZEN_EVALUATION_SITE_ID
    if draws_frozen_figures:
        E.plot_diagnostics(tag, y_test.to_numpy(), best.test_pred, X_test, ctx_test[CFG.TIME_COL])
    trees = [r for r in runs if r.name in TREE_MODELS]
    best_tree = min(trees, key=lambda r: r.cv_mae)
    imp = _importance(best_tree, X_test, y_test)
    if draws_frozen_figures:
        E.plot_importance(f"{tag}_{best_tree.name}", imp["features"],
                          None if imp["impurity"] is None else np.array(imp["impurity"]),
                          np.array(imp["permutation_mean"]), np.array(imp["permutation_std"]))

    meta = build_metadata(best, task=task, feature_set=feature_set, horizon=horizon_minutes,
                          features=names, X_train=X_dev, y_dev=y_dev, gt_dev=gt_dev, conformal=qs,
                          coverage=cov, extra={"mahalanobis": mahalanobis_reference(X_dev, tuple(maha_cols)),
                                               "validity_domain": derived_domain(df.loc[df["is_trainable"]]),
                                               "inputs_absent": [c for c in CFG.FEATURE_POOL if c not in df.columns],
                                               "inputs_excluded_as_leakage": list(excluded),
                                               "power_bounds": [None if v is None else float(v) for v in
                                                                (limits or {}).get("power_bounds", (0.0, None))],
                                               "selection_rule": "lowest mean CV MAE",
                                               "cv_scheme": cv_scheme,
                                               "max_lookback_minutes": MAX_LOOKBACK_MIN if task == "forecast" else 0,
                                               "site_id": site_id,
                                               "site": site_metadata(site_id),
                                               "training_days": int(ctx_dev[CFG.TIME_COL].dt.normalize().nunique())})
    if model_version:
        meta["model_version"] = model_version
    from src import quality as Q
    needs = Q.calibration_requirement(CFG.CONFORMAL_ALPHA)
    meta["conformal"].update(calibration_rows_by_regime=n_cal, min_calibration_rows=needs,
                             calibration_rows="trainable dev rows with every input of this model (clean rows only)")
    record = None
    if quality is not None:
        exclusions = Q.domain_exclusions(df, meta["validity_domain"])
        record = Q.model_record(quality, df=df, used=dev.union(test), held_out=test, missing_input=incomplete,
                                inputs=[c for c in CFG.FEATURE_POOL if c in X.columns or c in names],
                                excluded=excluded, domain=meta["validity_domain"], exclusions=exclusions,
                                calibration=n_cal, needs=needs, test_mae=best.result.mae, feature_set=feature_set)
        meta["domain_exclusions"] = exclusions
        meta["quality"] = record
    save_model(best.estimator, meta, tag, site_id)

    vs_baselines, baseline_diag, censoring = None, None, None
    if task == "forecast":
        from src.evaluate import censoring_diagnostic
        refs = {b: next(r for r in runs if r.name == b) for b in SIMPLE_BASELINES}
        ref_test = min(SIMPLE_BASELINES, key=lambda b: refs[b].result.mae)   # best simple baseline on test
        ref_cv = min(SIMPLE_BASELINES, key=lambda b: refs[b].cv_mae)         # best simple baseline in CV

        def skill(r: ModelRun, ref: ModelRun) -> dict:
            return {"test_skill": 1 - r.result.mae / ref.result.mae, "cv_skill": 1 - r.cv_mae / ref.cv_mae,
                    "beats_on_test": r.result.mae < ref.result.mae, "beats_on_cv": r.cv_mae < ref.cv_mae,
                    "folds_beaten": int(sum(a < b for a, b in zip(r.cv_fold_mae, ref.cv_fold_mae))),
                    "n_folds": len(ref.cv_fold_mae)}

        vs_baselines = {r.name: {"test_mae": r.result.mae, "cv_mae": r.cv_mae, "is_baseline": r.name in BASELINE_MODELS,
                                 **{f"vs_{b}": skill(r, ref) for b, ref in refs.items() if r.name != b},
                                 "vs_best_test": None if r.name == ref_test else {
                                     "reference": ref_test, **skill(r, refs[ref_test])},
                                 "vs_best_cv": None if r.name == ref_cv else {
                                     "reference": ref_cv, **skill(r, refs[ref_cv])}}
                        for r in runs}
        baseline_diag = {r.name: {**r.extras, "best_params": {k: str(v) for k, v in r.best_params.items()}}
                         for r in runs if r.name in (CSI_NAME, "climatology")}
        baseline_diag["reference_baseline_test"] = ref_test
        baseline_diag["reference_baseline_cv"] = ref_cv
        censoring = censoring_diagnostic(df, horizon_minutes)

    summary = {
        "task": task, "feature_set": feature_set, "horizon_minutes": horizon_minutes, "features": names,
        "n_dev": len(dev), "n_test": len(test), "n_origins_total": len(df),
        "n_test_days": int(ctx_test[CFG.TIME_COL].dt.normalize().nunique()),
        "test_note": "test = held-out whole days (stratified by month), trainable (unflagged) rows only",
        "vs_baselines": vs_baselines, "baseline_diagnostics": baseline_diag, "censoring": censoring,
        "selection_pool": "fitted models only (baselines excluded)",
        **({"rows_missing_an_input_excluded": int(len(incomplete))} if len(incomplete) else {}),
        "cv_scheme": cv_scheme, "folds": fold_info, "temp_quartile_edges": temp_edges, "search_space": search_space(task),
        "selected_model": best.name, "selection_rule": "lowest mean CV MAE",
        "best_on_test": min((r for r in runs if r.name not in BASELINE_MODELS), key=lambda r: r.result.mae).name,
        "simple_model": _simple_model_statement(runs), "conformal": {"half_width_by_regime": qs, **cov, "calibration_rows_by_regime": n_cal,
                      "min_calibration_rows": needs},
        "importance": imp,
        "runs": [{"name": r.name, "best_params": {k: str(v) for k, v in r.best_params.items()},
                  "cv_mae": r.cv_mae, "cv_std": r.cv_std, "result": r.result} for r in runs],
    }
    summary["site_id"] = site_id
    if record is not None:
        summary["quality"] = record
    save_json(summary, results_dir(site_id) / f"{tag}.json")
    return summary
