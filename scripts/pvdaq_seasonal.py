"""Predeclared 2023 plant holdout. Use public PVDAQ files only, offline."""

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

from scripts.research_pvdaq import LEADS, SITES, hourly, inputs, score

INVERTERS = (
    "inverter_1_ac_power_(kw)_inv_150143",
    "inverter_2_ac_power_(kw)_inv_150144",
)
HASHES = json.loads(Path(__file__).with_name("pvdaq_hashes.json").read_text())


def read_channels(
    folder: Path, filename: str, columns: tuple[str, ...]
) -> pd.DataFrame:
    meta = filename[:4] + "_system_metadata.json"
    for name in (filename, meta):
        with (folder / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != HASHES[name]:
                raise ValueError(f"File identity mismatch for {name}")
    info = json.loads((folder / meta).read_bytes())["Metrics"]
    for col in columns:
        field = info[col]
        if (
            field["units"].lower() != "kw"
            or field["calc_scale"] != 1
            or field["calc_offset"] != 0
            or field["common_name"] != "AC power"
        ):
            raise ValueError("Unexpected channel or scaling")
    return pd.read_csv(
        folder / filename,
        usecols=["measured_on", *columns],
        parse_dates=["measured_on"],
    ).set_index("measured_on")


def gross(values: pd.DataFrame) -> pd.Series:
    pair = values[list(INVERTERS)]
    return pair.where(np.isfinite(pair)).sum(axis=1, min_count=2)


def audit(folder: Path) -> list:
    inv = read_channels(folder, "9068_ac_power_data_20240101_20250430.csv", INVERTERS)
    fname, col, *_ = SITES["9068"]
    meter = read_channels(folder, fname, (col,))
    aligned = pd.concat(
        [gross(inv).rename("inverters"), meter[col].rename("meter")], axis=1
    )
    rows = []
    for month, b in aligned.groupby(aligned.index.to_period("M")):
        common = b.dropna()
        high = common[common.inverters >= 470]
        rows.append(
            dict(
                month=str(month),
                common=len(common),
                meter_present=int(b.meter.notna().sum()),
                inverters_present=int(b.inverters.notna().sum()),
                active_inverter_samples=len(high),
                active_with_negative_meter=int((high.meter < 0).sum()),
                signed_correlation=float(common.meter.corr(common.inverters))
                if len(common) > 1
                and common.meter.nunique() > 1
                and common.inverters.nunique() > 1
                else None,
                active_with_meter_below_47_kw=int((high.meter.abs() < 47).sum()),
            )
        )
    return rows


def design(y: pd.Series, lead: int) -> pd.DataFrame:
    if lead not in LEADS:
        raise ValueError("Unsupported lead")
    x = inputs(y, lead)
    for name, base, n in (("recent", x.daily, 28), ("annual", y.shift(351 * 24), 29)):
        grouped = base.groupby(base.index.hour)
        x[name + "_median"] = grouped.transform(
            lambda a: a.rolling(n, min_periods=14).median()
        )
        x[name + "_p90"] = grouped.transform(
            lambda a: a.rolling(n, min_periods=14).quantile(0.9)
        )
    cutoff = x.persistence
    prior = (
        cutoff.shift(24)
        .groupby(cutoff.index.hour)
        .transform(lambda a: a.rolling(28, min_periods=14).median())
    )
    for k in range(3):
        x["latest_" + str(k)] = cutoff.shift(k)
        x["typical_" + str(k)] = prior.shift(k)
    return x


def run(folder: Path):
    series = {}
    for sid, (file, col, step, cap, _) in SITES.items():
        if sid == "9068":
            raw = gross(read_channels(folder, "9068_ac_power_data.csv", INVERTERS))
        else:
            raw = read_channels(folder, file, (col,))[col]
        series[sid] = hourly(raw, step, cap).loc[:"2023"]
    train = series["2107"].loc[:"2020"]
    rows = []
    with threadpool_limits(limits=1):
        for lead in LEADS:
            x = design(train, lead).loc["2019":]
            original = inputs(train, lead).loc["2019":].dropna()
            original = original.loc[train.loc[original.index].notna()]
            x = x.loc[original.index]

            def fit(frame):
                model = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=60,
                    max_leaf_nodes=15,
                    early_stopping=False,
                    random_state=42,
                )
                return model.fit(frame, train.loc[frame.index])

            prior, model = fit(original), fit(x)
            for site, y in series.items():
                result = score(
                    y.loc["2021":],
                    lead,
                    model,
                    SITES[site][-2],
                    "2023-01-01",
                    design=design,
                    comparator=prior,
                )
                rows.append(
                    dict(
                        site=site,
                        target="inverter sum" if site == "9068" else "meter",
                        fit_rows=len(x),
                        **result,
                    )
                )
    return dict(records=rows, channel_check=audit(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    results = run(args.folder)
    results["seconds"] = time.perf_counter() - started
    report = json.dumps(results, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf8") as out:
        out.write(report + "\n")
