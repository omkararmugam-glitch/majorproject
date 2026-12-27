"""Optional chronological Optuna study. Only development days enter the search."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.features import add_physical_features
from src.ingestion.train import physics_chain
from src.research_ml import FIELDS, SEED, candidate, split_days


def folds(index: pd.DatetimeIndex):
    train_end, _ = split_days(index)
    days = index[index < train_end].normalize().unique()
    for i in range(2, 5):
        begin = days[len(days) * i // 5]
        end = days[len(days) * (i + 1) // 5] if i < 4 else train_end
        yield index < begin, (index >= begin) & (index < end)


def tune(
    data: pd.DataFrame, capacity: float, gamma: float, trials: int, output: Path
) -> dict:
    import optuna

    if not 1 <= trials <= 30 or not 0 < capacity < np.inf or not -0.02 <= gamma <= 0:
        raise ValueError("Check trial budget, capacity or coefficient")
    splits = list(folds(data.index))
    dev = data.loc[data.index < split_days(data.index)[0], FIELDS + ["power"]].astype(
        float
    )
    dev = dev[
        np.isfinite(dev).all(axis=1)
        & (dev[["power", "wind_speed", "irradiance"]] >= 0).all(axis=1)
    ]
    x = add_physical_features(dev[FIELDS])
    base = pd.Series(physics_chain(dev, capacity, gamma), index=dev.index)
    target = dev.power - base
    output.mkdir(exist_ok=False, parents=True)

    def objective(trial):
        loss = []
        for i, (a, b) in enumerate(splits):
            fit = dev.index.isin(data.index[a])
            val = dev.index.isin(data.index[b])
            if not fit.any() or not val.any():
                raise ValueError("An empty temporal fold cannot be scored")
            model = candidate("hist_gradient_boosting").set_params(
                max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 32),
                learning_rate=trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                l2_regularization=trial.suggest_float(
                    "l2_regularization", 0.001, 10, log=True
                ),
            )
            model.fit(x[fit], target[fit])
            pred = np.clip(base[val] + model.predict(x[val]), 0, capacity)
            loss.append(float((pred - dev.power[val]).abs().mean()))
            trial.report(float(np.mean(loss)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(loss))

    study = optuna.create_study(
        storage="sqlite:///" + (output / "study.db").resolve().as_posix(),
        study_name="pvwatts-residual",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
    )
    with threadpool_limits(limits=1):
        study.optimize(objective, n_trials=trials, n_jobs=1)
    result = dict(
        seed=SEED,
        optuna=optuna.__version__,
        params=study.best_params,
        dev_mae_w=study.best_value,
        dev_end=str(dev.index.max()),
        trials=trials,
        dev_hash=hashlib.sha256(dev.to_csv().encode()).hexdigest(),
        states=[t.state.name for t in study.trials],
        capacity_w=capacity,
        gamma=gamma,
        action="development only; no test evaluation or promotion",
    )
    (output / "dev.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    from src.site_data import load_site_clean

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site")
    p.add_argument("output", type=Path)
    p.add_argument("--capacity-w", required=True, type=float)
    p.add_argument("--gamma", required=True, type=float)
    p.add_argument("--trials", type=int, default=4)
    args = p.parse_args()
    print(
        tune(
            load_site_clean(args.site).set_index("timestamp"),
            args.capacity_w,
            args.gamma,
            args.trials,
            args.output,
        )
    )
