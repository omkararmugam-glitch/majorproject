"""Offline Solar Data Prize benchmark. See research/PVDAQ_PROTOCOL.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.forward_study import forecasts
from src.research_ml import interval

SITES = {
    "2107": (
        "2107_meter_15m_data.csv",
        "meter_revenue_grade_ac_output_meter_149578",
        15,
        893,
        "2022-01-01",
    ),
    "9069": (
        "9069_meter_data.csv",
        "meter_2_ac_power_(kw)_meter_151053",
        5,
        38700,
        "2022-01-01",
    ),
    "9068": (
        "9068_meter_data_20240101_20250430.csv",
        "meter_ac_power_(kw)_meter_150150",
        5,
        4700,
        "2024-05-01",
    ),
}
LEADS = (1, 24, 168, 720)


def hourly(values: pd.Series, step: int, capacity: float) -> pd.Series:
    t = values.index
    if (
        not isinstance(t, pd.DatetimeIndex)
        or t.hasnans
        or not t.is_unique
        or not t.is_monotonic_increasing
    ):
        raise ValueError("Unordered or duplicate timestamps")
    if (
        step not in (5, 15)
        or not t.equals(t.floor(f"{step}min"))
        or not 0 < capacity < np.inf
    ):
        raise ValueError("Invalid cadence or capacity")
    values = values.where(values.abs() <= capacity * 1.25).clip(lower=0) / capacity
    bins = values.resample("h", closed="right", label="right")
    return bins.mean().where(bins.count() == 60 // step)


def inputs(y: pd.Series, lead: int) -> pd.DataFrame:
    x = forecasts(y, lead, delay=1)
    x["fixed"] = (x.daily + x.climate) / 2
    x["hour"] = x.index.hour
    angle = x.index.dayofyear * (2 * np.pi / 365.25)
    x["season_sin"] = np.sin(angle)
    x["season_cos"] = np.cos(angle)
    return x


def radius(errors: pd.Series, lead: int) -> pd.Series:
    # Shift whole days to retain the target hour even for short leads.
    prior = errors.shift(24 * ((lead + 24) // 24))

    def order_stat(a):
        valid = a[np.isfinite(a)]
        rank = int(np.ceil(0.9 * (len(valid) + 1))) - 1
        return np.partition(valid, rank)[rank]

    return prior.groupby(prior.index.hour).transform(
        lambda g: g.rolling(60, min_periods=20).apply(order_stat, raw=True)
    )


def score(y, lead, model, capacity, start, *, design=inputs, comparator=None):
    x = design(y, lead)
    reference = ["persistence", "daily", "weekly", "climate", "fixed"]
    complete = x[reference].notna().all(axis=1)
    estimate = pd.Series(np.nan, index=x.index)
    estimate.loc[complete] = np.clip(model.predict(x.loc[complete]), 0, 1.25)
    widths = radius((estimate - y).abs(), lead)
    window = pd.date_range(start, periods=8760, freq="h")
    data = x[["persistence", "daily", "weekly", "climate", "fixed"]].assign(
        ml=estimate, actual=y, radius=widths
    )
    data = data.reindex(window).dropna()
    if len(data) < 240:
        raise ValueError("Insufficient complete pairs")
    losses = (
        data.drop(columns=["actual", "radius"]).sub(data.actual, axis=0).abs()
        * capacity
    )
    lo = (data.ml - data.radius).clip(lower=0)
    hi = (data.ml + data.radius).clip(upper=1.25)
    covered = data.actual.between(lo, hi)
    ci = interval(losses.ml - losses.fixed)
    quarters = (
        covered.groupby(data.index.quarter).agg(["size", "mean"]).reindex([1, 2, 3, 4])
    )
    extra = {}
    if comparator is not None:
        prior = np.clip(comparator.predict(inputs(y, lead).loc[data.index]), 0, 1.25)
        old_loss = (data.actual - prior).abs() * capacity
        extra["original_mae_kw"] = old_loss.mean()
        extra["delta_original_ci95_kw"] = interval(losses.ml - old_loss)
    return dict(
        **extra,
        lead_h=lead,
        scheduled=len(window),
        matched=len(data),
        coverage=covered.mean(),
        daytime_coverage=covered[data.index.hour.isin(range(8, 17))].mean(),
        width_kw=((hi - lo) * capacity).mean(),
        mae_kw=losses.mean().to_dict(),
        delta_ci95_kw=ci,
        quarters=quarters.to_dict(orient="index"),
        calibration_pass=bool(
            len(data) >= 0.8 * len(window)
            and (quarters["size"] >= 500).all()
            and 0.85 <= covered.mean() <= 0.95
        ),
        improvement_pass=bool(
            ci[1] < 0 and losses.ml.mean() < losses.drop(columns="ml").mean().min()
        ),
    )


def run(folder: Path):
    hashes = json.loads(Path(__file__).with_name("pvdaq_hashes.json").read_text())
    series = {}
    for site, (filename, col, step, cap, start) in SITES.items():
        meta = site + "_system_metadata.json"
        for name in (filename, meta):
            with (folder / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Unexpected input {name}")
        m = json.loads((folder / meta).read_bytes())["Metrics"][col]
        if m["units"].lower() != "kw" or m["calc_scale"] != 1 or m["calc_offset"] != 0:
            raise ValueError("Changed meter scaling")
        data = pd.read_csv(
            folder / filename, usecols=["measured_on", col], parse_dates=["measured_on"]
        ).set_index("measured_on")
        series[site] = (
            hourly(data[col], step, cap).loc["2018":]
            if site == "2107"
            else hourly(data[col], step, cap).loc["2020":]
        )
    rows = []
    with threadpool_limits(limits=1):
        for lead in LEADS:
            train = series["2107"].loc[:"2020"]
            x = inputs(train, lead).loc["2019":].dropna()
            x = x[train.loc[x.index].notna()]
            model = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=60,
                max_leaf_nodes=15,
                early_stopping=False,
                random_state=42,
            )
            model.fit(x, train.loc[x.index])
            for site, y in series.items():
                capacity, start = SITES[site][-2:]
                rows.append(
                    dict(
                        site=site,
                        fit_rows=len(x),
                        start=start,
                        **score(y, lead, model, capacity, start),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    records = run(args.folder)
    result = json.dumps(
        dict(seconds=time.perf_counter() - started, records=records),
        indent=2,
        allow_nan=False,
    )
    with args.output.open("x", encoding="utf8") as f:
        f.write(result + "\n")
