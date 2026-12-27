"""Forward comparison on dates beyond the last 30-day development window."""
import sys
from pathlib import Path

import pandas as pd

from scripts.check_five_sites import predict, sources


def run(folder, household, out, *, earlier=False):
    out.mkdir(exist_ok=False, parents=True)
    rows, hours = [], []
    for site, y, meta, year in sources(folder, household):
        dates = (("2023-02-01", "2023-10-31", "3D") if year == 2022
                 else ("2018-01-20", "2018-02-03", "D"))
        if earlier:
            if year != 2017:
                continue
            dates = ("2016-03-01", "2016-11-30", "3D")
        for t in pd.date_range(*dates[:2], freq=dates[2], tz=y.index.tz):
            old, last = predict(y, t, meta)
            new, _ = predict(y, t, meta, blend=True)
            df = pd.DataFrame(dict(previous=old.gridmind, blend=new.gridmind,
                                   reference=old.baseline, actual=y.reindex(old.index)))
            assert df.previous.iloc[24:].equals(df.blend.iloc[24:])
            for days in (1, 7, 28, 30):
                part = df.iloc[:24*days]
                item = dict(site=site, start=t.isoformat(), last=last.isoformat(), days=days,
                            missing_actual=int(part.actual.isna().sum()),
                            missing_reference=int(part.reference.isna().sum()))
                if not part.isna().any().any():
                    item.update(part.sum().to_dict())
                    if days == 1:
                        hours.append(part.assign(site=site, hour=part.index.map(lambda x: x.isoformat())))
                rows.append(item)
        print(site, flush=True)
    windows = pd.DataFrame(rows)
    details = pd.concat(hours)
    windows.to_csv(out/'windows.csv', index=False)
    details.to_csv(out/'hours.csv', index=False)
    scores = []
    for n in (0, 1, 7, 28, 30):
        data = details if not n else windows[windows.days == n].dropna()
        for site, g in data.groupby('site'):
            errors = g[['previous','blend','reference']].sub(g.actual, axis=0).abs()
            if g.actual.sum() > 0:
                scores.append(dict(days=n, site=site, count=len(g),
                                   **(100 * errors.sum()/g.actual.sum()).to_dict()))
    results = pd.DataFrame(scores)
    results.to_csv(out/'scores.csv', index=False)
    print(results.round(2).to_string(index=False))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), earlier="--earlier" in sys.argv[4:])
