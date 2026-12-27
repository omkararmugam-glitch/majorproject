"""Historical check of GridMind My Sites rolling forecasts. See research/FIVE_SITE_PROTOCOL.md."""
from datetime import timezone, timedelta
from pathlib import Path
import argparse
import json
import hashlib

import numpy as np
import pandas as pd

from scripts.pvdaq_seasonal import INVERTERS, gross, read_channels
from scripts.research_pvdaq import SITES, hourly
from src.config import CFG
from src.forward_study import opsd
from src.site_outlook import HOUR, profile


def sources(folder, household):
    for sid, offset in (("2107", -8), ("9069", -5), ("9068", -7)):
        file, col, step, cap, _ = SITES[sid]
        if sid == "9068":
            native = gross(read_channels(folder, "9068_ac_power_data.csv", INVERTERS))
        else:
            native = read_channels(folder, file, (col,))[col]
        info = json.loads((folder / (sid + "_system_metadata.json")).read_bytes())
        location, mount = info["Site"], info["Mount"]["Mount 0"]
        meta = dict(latitude=location["latitude"], longitude=location["longitude"],
                    altitude_m=location["elevation(m)"], rated_capacity_w=1000 * info["System"]["power(kW DC)"])
        if mount["tracking"] == "f":
            meta.update(tilt=mount["tilt"], azimuth=mount["azimuth"])
        # PVDAQ readings represent interval ends. A mean kW over an hour gives kWh.
        energy = hourly(native, step, cap) * cap
        energy.index = (energy.index - HOUR).tz_localize(timezone(timedelta(hours=offset)))
        yield sid, energy, meta, 2022
    meters = opsd(household)
    for meter in (4, 6):
        key = f"DE_KN_residential{meter}_pv"
        energy = meters[key].copy()
        energy.index = (energy.index - HOUR).tz_convert(timezone(timedelta(hours=1)))
        yield key, energy, dict(latitude=47.66, longitude=9.18), 2017


def predict(y, start, meta, *, blend=False):
    if y.index.has_duplicates or not y.index.is_monotonic_increasing:
        raise ValueError("Supply sorted distinct hours")
    past = y.loc[(y.index >= start - 365 * 24 * HOUR) & (y.index < start - HOUR)].dropna()
    record = pd.DataFrame({CFG.TIME_COL: past.index, CFG.TARGET: past.to_numpy() * 1000})
    forecast, last = profile(record, meta, start, blend=blend)
    if last >= start - HOUR or not forecast.index.equals(pd.date_range(start, periods=720, freq="h")):
        raise ValueError("Unexpected time alignment")
    if not np.isfinite(forecast.kWh).all() or (forecast.kWh < 0).any() or forecast.weather.any():
        raise ValueError("Invalid offline forecast")
    reference = past.reindex(pd.date_range(start - 192 * HOUR, periods=168, freq="h"))
    by_hour = reference.groupby(reference.index.hour)
    mean = by_hour.mean().where(by_hour.count() >= 4)
    return pd.DataFrame({"gridmind": forecast.kWh, "baseline": mean.reindex(forecast.index.hour).to_numpy(),
                         "low": forecast.low, "high": forecast.high}), last


def evaluate(sid, y, meta, year):
    totals, detail = [], []
    for month in range(1, 13):
        for day in (1, 11, 21):
            start = pd.Timestamp(year=year, month=month, day=day, tz=y.index.tz)
            pred, last = predict(y, start, meta)
            pred["actual"] = y.reindex(pred.index)
            for days in (1, 7, 28, 30):
                part = pred.iloc[:days * 24]
                valid = part[["gridmind", "baseline", "actual"]].notna().all(axis=1)
                row = dict(site=sid, start=start.isoformat(), last_input=last.isoformat(), days=days,
                           valid_hours=int(valid.sum()), missing_actual=int(part.actual.isna().sum()),
                           missing_baseline=int(part.baseline.isna().sum()), complete=bool(valid.all()))
                if valid.all():
                    for key in ("gridmind", "baseline", "actual"):
                        row[key] = float(part[key].sum())
                    row["error"] = row["gridmind"] - row["actual"]
                    if days == 1:
                        for index, r in part.iterrows():
                            detail.append(dict(site=sid, start=start.isoformat(), hour=index.isoformat(), **r.to_dict()))
                totals.append(row)
    return pd.DataFrame(totals), pd.DataFrame(detail)


def metrics(g):
    actual = g.actual.sum()
    if not len(g) or actual <= 0:
        return {"count": len(g)}
    error = g.gridmind - g.actual
    ref = g.baseline - g.actual
    positive = g.actual > 0
    return dict(count=len(g), mean_actual_kwh=g.actual.mean(), mean_prediction_kwh=g.gridmind.mean(),
                mae_kwh=error.abs().mean(), wape=error.abs().sum()/actual,
                baseline_wape=ref.abs().sum()/actual, bias=error.sum()/actual,
                within_5=int((error[positive].abs() <= 0.05*g.actual[positive]).sum()),
                positive=int(positive.sum()), wins=int((error.abs()<ref.abs()).sum()))


def run(folder, household, out):
    out.mkdir(exist_ok=False, parents=True)
    all_totals, all_hours, results = [], [], []
    for sid, y, meta, year in sources(folder, household):
        totals, hours = evaluate(sid, y, meta, year)
        all_totals.append(totals)
        all_hours.append(hours)
        for days in (1, 7, 28, 30):
            group = totals.loc[(totals.days == days) & totals.complete]
            results.append(dict(site=sid, days=days, **metrics(group)))
        print(sid, results[-4], flush=True)
    pd.concat(all_totals).to_csv(out / "windows.csv", index=False)
    pd.concat(all_hours).to_csv(out / "hourly.csv", index=False)
    pd.DataFrame(results).to_csv(out / "scores.csv", index=False)
    root = Path(__file__).resolve().parents[1]
    paths = ["scripts/check_five_sites.py", "src/site_outlook.py", "src/forward_study.py",
             "scripts/pvdaq_seasonal.py", "scripts/research_pvdaq.py", "scripts/pvdaq_hashes.json"]
    hashes = {k: hashlib.sha256((root/k).read_bytes()).hexdigest() for k in paths}
    (out / "code_hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "household", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.folder, args.household, args.out)
