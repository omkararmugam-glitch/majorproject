"""Opt-in site experiments. No registry writes or automatic promotion."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.features import add_physical_features
from src.ingestion.train import physics_chain

FIELDS = ["irradiance", "module_temp", "ambient_temp", "wind_speed"]
SEED = 42


def candidate(name: str, seed: int = SEED):
    """One CPU worker. Only load the requested optional library."""
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=48, min_samples_leaf=3, random_state=seed, n_jobs=1
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=75, early_stopping=False, random_state=seed
        )
    if name == "elastic_net":
        return make_pipeline(
            StandardScaler(), ElasticNet(alpha=0.001, max_iter=10000, random_state=seed)
        )
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=100,
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
        )
    if name not in {
        "linear",
        "ridge",
        "lasso",
        "random_forest",
        "gradient_boosting",
        "xgboost",
        "lightgbm",
    }:
        raise ValueError("Unknown research candidate")
    from src.models import model_registry

    factories = model_registry()
    if name not in factories:
        raise ImportError(f"Optional model unavailable: {name}")
    model = factories[name][0]()
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    return model


def interval(delta: pd.Series, seed: int = SEED) -> list[float]:
    """Paired mean loss difference, resampling whole days with their row counts."""
    if not isinstance(delta.index, pd.DatetimeIndex) or not np.isfinite(delta).all():
        raise ValueError("Need paired timestamped losses")
    daily = delta.groupby(delta.index.normalize()).agg(["sum", "count"])
    if len(daily) < 10:
        raise ValueError("Need ten independent day blocks at minimum")
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(daily), size=(2000, len(daily)))
    means = daily["sum"].to_numpy()[draws].sum(1) / daily["count"].to_numpy()[
        draws
    ].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def split_days(index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    if index.hasnans or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Require sorted unique valid timestamps")
    days = index.normalize().unique()
    if len(days) < 60:
        raise ValueError("Need at least 60 days")
    return days[int(0.6 * len(days))], days[int(0.8 * len(days))]


def conditional(
    data: pd.DataFrame,
    capacity: float,
    gamma: float,
    model_name: str,
    output: Path,
    provenance: str,
    allow_night_zero: bool = False,
) -> dict:
    """Known environmental inputs only. Capacity is a user-declared hard output limit in W."""
    if provenance not in {"synthetic", "measured", "unknown"}:
        raise ValueError("Declare dataset origin")
    if not np.isfinite(capacity) or capacity <= 0 or not -0.02 <= gamma <= 0:
        raise ValueError("Check capacity and fractional temperature coefficient")
    # Persist equivalent integer and float nameplates identically across CLI and Python runs.
    capacity, gamma = float(capacity), float(gamma)
    raw = data[FIELDS + ["power"]].astype(float)
    train_end, test_start = split_days(raw.index)
    valid = (
        np.isfinite(raw).all(axis=1)
        & raw.irradiance.ge(0)
        & raw.wind_speed.ge(0)
        & raw.power.ge(0)
    )
    frame = raw.loc[valid]
    x = add_physical_features(frame[FIELDS])
    y = frame.power
    physical = pd.Series(physics_chain(frame, capacity, gamma), index=y.index)
    train = y.index < train_end
    val = (y.index >= train_end) & (y.index < test_start)
    test = y.index >= test_start
    if (
        min(int(m.sum()) for m in (train, val, test)) < 20
        or (frame.irradiance[train] > 0).sum() < 20
    ):
        raise ValueError("Insufficient valid rows")
    night = frame.irradiance.eq(0) & allow_night_zero

    def constrain(p: pd.Series) -> pd.Series:
        return p.clip(0, capacity).mask(night, 0.0)

    pred = {"physics": constrain(physical)}
    timings, models, violations = {}, {}, {}
    with threadpool_limits(limits=1):
        for key, target in [("ml", y), ("residual", y - physical)]:
            fitted = candidate(model_name)
            tick = time.perf_counter()
            fitted.fit(x[train], target[train])
            fit = time.perf_counter() - tick
            tick = time.perf_counter()
            estimate = pd.Series(fitted.predict(x), index=y.index)
            timings[key] = {"fit_s": fit, "batch_predict_s": time.perf_counter() - tick}
            if key == "residual":
                estimate += physical
            violations[key] = int(
                ((estimate[test] > capacity) | (estimate[test] < 0)).sum()
            )
            pred[key] = constrain(estimate)
            models[key] = fitted
        perm = permutation_importance(
            models["ml"],
            x[val],
            y[val],
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=SEED,
            n_jobs=1,
        )

    def mix(w: float) -> pd.Series:
        return w * pred["ml"] + (1 - w) * pred["physics"]

    weight = min(
        np.linspace(0, 1, 21), key=lambda w: (mix(w)[val] - y[val]).abs().mean()
    )
    pred["ensemble"] = mix(weight)
    scores = {}
    base = (pred["physics"][test] - y[test]).abs()
    for key, estimate in pred.items():
        err = estimate[test] - y[test]
        mae = err.abs().mean()
        scores[key] = dict(
            mae_w=mae,
            rmse_w=np.sqrt((err**2).mean()),
            bias_w=err.mean(),
            nmae_pct=100 * mae / capacity,
            skill=1 - mae / base.mean() if base.mean() else None,
            delta_mae_ci95_w=interval(err.abs() - base),
            daylight_mae_w=err[frame.irradiance[test] > 0].abs().mean(),
        )
    result = dict(
        task="conditional",
        origin=provenance,
        candidate=model_name,
        input_sha256=hashlib.sha256(raw.to_csv().encode()).hexdigest(),
        feature_version="env-physical-v1",
        seed=SEED,
        val_start=str(train_end),
        test_start=str(test_start),
        rows=[int(m.sum()) for m in (train, val, test)],
        test_eligible=int((raw.index >= test_start).sum()),
        excluded_rows=int((~valid).sum()),
        capacity_w=capacity,
        gamma=gamma,
        night_zero=allow_night_zero,
        validation_ml_weight=weight,
        validation_permutation_mae_w=dict(zip(x.columns, perm.importances_mean)),
        metrics=scores,
        raw_violations=violations,
        timing=timings,
        promotion="blocked: exploratory comparison only",
    )
    # Keep assessment labels, held-out scores and wall-clock measurements outside the estimator.
    settings = {k: result[k] for k in ("feature_version", "seed", "candidate", "capacity_w",
                                      "gamma", "night_zero", "validation_ml_weight", "origin")}
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(
        {"models": models, "columns": list(x), "settings": settings},
        output / "candidate.joblib",
    )
    pd.DataFrame(dict(actual=y, **pred)).loc[test].to_csv(output / "paired.csv")
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    return result
