"""Replay the last complete 30-day period with a one-hour input embargo."""
from datetime import timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scripts.check_five_sites import HOUR, opsd, predict, sources


def replay(y, meta, start, out):
    grid = pd.date_range(start, periods=720, freq="h")
    initial = y.loc[(y.index >= start - 8760*HOUR) & (y.index < start-HOUR)].dropna()
    initial.rename("energy_kWh").to_csv(out / "history.csv", index_label="hour_start")
    fixed, _ = predict(initial, start, meta)
    fixed = fixed.rename(columns={"gridmind":"fixed", "baseline":"fixed_reference"})
    fixed.to_csv(out / "issued_30_days.csv", index_label="hour_start")
    chunks = []
    for issue in grid[::24]:
        past = y.loc[(y.index >= issue - 8760*HOUR) & (y.index < issue-HOUR)].dropna()
        original, last = predict(past, issue, meta)
        blend, _ = predict(past, issue, meta, blend=True)
        chunks.append(pd.DataFrame(dict(issued_at=issue.isoformat(), last_input=last.isoformat(),
                       refreshed=original.gridmind.iloc[:24], blend=blend.gridmind.iloc[:24],
                       reference=original.baseline.iloc[:24])))
    result = fixed.join(pd.concat(chunks), validate="one_to_one")
    if not result.index.equals(grid) or not np.allclose(result.fixed[:24], result.refreshed[:24]):
        raise ValueError("Issue alignment failure")
    result.to_csv(out / "all_predictions.csv", index_label="hour_start")
    result["actual"] = y.reindex(grid)
    if result[["actual","fixed","refreshed","blend","reference"]].isna().any().any():
        raise ValueError("Incomplete scoring window")
    result.actual.to_csv(out / "actuals.csv", index_label="hour_start")
    result.to_csv(out / "comparison.csv", index_label="hour_start")
    daily = result[["actual","fixed","refreshed","blend","reference"]].resample("D").sum(min_count=24)
    daily.to_csv(out / "daily.csv", index_label="day_start")
    return result, daily


def run(folder, household, out):
    out.mkdir(exist_ok=False)
    _, ga, metadata, _ = next(row for row in sources(folder, household) if row[0] == "9069")
    home = opsd(household)["DE_KN_residential3_pv"].copy()
    home.index = (home.index-HOUR).tz_convert(timezone(timedelta(hours=1)))
    rows = []
    for label, y, meta, day in [
        ("Georgia_9069", ga, metadata, "2023-10-30"),
        ("Germany_Home3", home, dict(latitude=47.66,longitude=9.18), "2018-08-26")]:
        target = out / label
        target.mkdir()
        data, daily = replay(y, meta, pd.Timestamp(day, tz=y.index.tz), target)
        for grain, df in [("Hour",data),("Day",daily),("30 days",daily.sum().to_frame().T)]:
            for model in ["fixed","refreshed","blend","reference"]:
                error = df[model]-df.actual
                rows.append(dict(site=label, period=grain, method=model,
                    actual_kWh=df.actual.sum(), predicted_kWh=df[model].sum(),
                    MAE_kWh=error.abs().mean(), WAPE_pct=100*error.abs().sum()/df.actual.sum(),
                    positive=int((df.actual>0).sum()),
                    within10=int(((df.actual>0)&(error.abs()<=df.actual*.10)).sum()),
                    within5=int(((df.actual>0)&(error.abs()<=df.actual*.05)).sum())))
    scores=pd.DataFrame(rows)
    scores.to_csv(out / "scores.csv",index=False)
    print(scores.round(2).to_string(index=False))


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
