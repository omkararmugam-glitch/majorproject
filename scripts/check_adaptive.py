"""Matched local predictions on non-overlapping 30-day windows."""
import sys
from pathlib import Path
import pandas as pd

from scripts.check_five_sites import sources, CFG, profile, HOUR


def select_model(df):
    """Use only fully observed earlier issues with the site's one-hour embargo."""
    result = df.copy()
    result["chosen"] = "original"
    for (_, hours), group in df.groupby(["site", "hours"]):
        starts = pd.to_datetime(group.start, utc=True)
        for i, start in starts.items():
            past = group[(starts + hours * HOUR <= start - HOUR) & group.actual.notna()]
            if len(past) < 3:
                continue
            gain = (past.original - past.actual).abs().sum() - (past.adaptive - past.actual).abs().sum()
            if gain > .01 * past.actual.sum():
                result.loc[i, "chosen"] = "adaptive"
    result["prediction"] = result.original.where(result.chosen == "original", result.adaptive)
    return result


def run(folder, household, out, shift=0, method='adaptive'):
    rows = []
    for site, y, meta, year in sources(folder, household):
        first = pd.Timestamp(year=year, month=1, day=4, tz=y.index.tz) + pd.Timedelta(days=shift)
        end = y.dropna().index.max() - 719 * HOUR
        for t in pd.date_range(first, end, freq="30D"):
            past = y.loc[(y.index >= t - 4*366*24*HOUR) & (y.index < t-HOUR)].dropna()
            record = pd.DataFrame({CFG.TIME_COL: past.index, CFG.TARGET: past.to_numpy()*1000})
            base, last = profile(record, meta, t, blend=True)
            new, _ = profile(record, meta, t, blend=True, **{method: True})
            assert last < t-HOUR and new.index.equals(base.index)
            assert new.kWh.between(0, new.attrs["capacity"]).all()
            actual = y.reindex(base.index)
            for hours in (24, 168, 720):
                a = actual.iloc[:hours]
                rows.append(dict(site=site, start=t.isoformat(), last=last.isoformat(), hours=hours,
                                 missing=a.isna().sum(), actual=a.sum(min_count=hours),
                                 original=base.kWh.iloc[:hours].sum(), adaptive=new.kWh.iloc[:hours].sum()))
        print(site, flush=True)
    df = select_model(pd.DataFrame(rows))
    df.rename(columns={"adaptive": method}).replace({"chosen": {"adaptive": method}}).to_csv(
        out, index=False, mode="x")
    for (h, site), g in df.dropna().groupby(["hours", "site"]):
        errors = g[["original","adaptive","prediction"]].sub(g.actual, axis=0).abs()
        print(h, site, len(g), (100*errors.sum()/g.actual.sum()).round(2).tolist(),
              (errors.prediction <= .1*g.actual).sum())


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), shift=int(sys.argv[4]) if len(sys.argv)>4 else 0, method=sys.argv[5] if len(sys.argv)>5 else "adaptive")
