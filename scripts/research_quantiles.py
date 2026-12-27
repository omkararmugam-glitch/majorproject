"""Fixed 24-hour direct quantiles. Retrospective OPSD analysis only."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

from src.forward_study import HOUR, forecasts, opsd

LEVELS = (0.1, 0.5, 0.9)


def score(values: np.ndarray, estimates: np.ndarray) -> dict:
    if (
        estimates.shape != (len(values), 3)
        or len(values) == 0
        or not np.isfinite(estimates).all()
    ):
        raise ValueError("Need three finite quantiles per observation")
    q = np.sort(np.maximum(estimates, 0), axis=1)
    miss = np.maximum(q[:, 0] - values, 0) + np.maximum(values - q[:, 2], 0)
    return dict(
        crossed=int((np.diff(estimates, axis=1) < 0).any(axis=1).sum()),
        coverage80=float((miss == 0).mean()),
        width=float((q[:, 2] - q[:, 0]).mean()),
        score80=float((q[:, 2] - q[:, 0] + 10 * miss).mean()),
        **{
            f"pinball{int(level * 100)}": float(
                mean_pinball_loss(values, q[:, i], alpha=level)
            )
            for i, level in enumerate(LEVELS)
        },
    )


def features(y: pd.Series) -> pd.DataFrame:
    x = forecasts(y, 24).drop(columns="persistence")
    for name, angle in [
        ("hour", y.index.hour / 24),
        ("year", y.index.dayofyear / 365.25),
    ]:
        x[name + "_sin"] = np.sin(2 * np.pi * angle)
        x[name + "_cos"] = np.cos(2 * np.pi * angle)
    x["prior_mean"] = y.shift(24).rolling(24, min_periods=20).mean()
    x["prior_std"] = y.shift(24).rolling(24, min_periods=20).std()
    return x


def benchmark(y: pd.Series) -> dict:
    y = y.loc[y.first_valid_index() : y.last_valid_index()]
    x = features(y)
    issue = y.index - 24 * HOUR
    cal, test = [y.index[int(len(y) * r)].floor("D") for r in (0.65, 0.80)]
    available = x.notna().all(axis=1) & y.notna()
    fit = available & (y.index < cal)
    calibrate = available & (issue >= cal) & (y.index < test)
    evaluate = available & (issue >= test)
    if min(fit.sum(), calibrate.sum(), evaluate.sum()) < 100:
        raise ValueError("Not enough complete observations")
    forecasts_q = []
    with threadpool_limits(limits=1):
        for level in LEVELS:
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=level,
                max_iter=40,
                max_leaf_nodes=12,
                early_stopping=False,
                random_state=42,
            )
            model.fit(x[fit], y[fit])
            forecasts_q.append(model.predict(x))
    q = np.sort(np.clip(np.column_stack(forecasts_q), 0, None), axis=1)
    residual = np.maximum(
        q[calibrate, 0] - y[calibrate], y[calibrate] - q[calibrate, 2]
    )
    adjustment = max(
        0.0, float(np.sort(residual)[int(np.ceil(0.8 * (len(residual) + 1))) - 1])
    )
    actual = y[evaluate].to_numpy()
    raw = np.column_stack(forecasts_q)[evaluate]
    adjusted = q[evaluate] + np.array([-adjustment, 0, adjustment])
    return dict(
        fit=int(fit.sum()),
        calibration=int(calibrate.sum()),
        scheduled=int((issue >= test).sum()),
        n=len(actual),
        test_issue=str(test),
        widening_kwh=adjustment,
        **score(actual, raw),
        **{"adjusted_" + k: v for k, v in score(actual, adjusted).items()},
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = pd.DataFrame(
        [
            dict(channel=key, **benchmark(values))
            for key, values in opsd(args.csv).items()
        ]
    )
    result.to_csv(args.output, mode="x", index=False)
    print(result.mean(numeric_only=True))
