"""GEFCom2014 solar task 15. Fixed Jan-Jun 2014 evaluation on forecast inputs."""
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

KEY = ["ZONEID", "TIMESTAMP"]
WX = ["VAR164", "VAR165", "VAR166", "VAR167", "VAR169", "VAR178"]


def features(g):
    t = pd.to_datetime(g.TIMESTAMP, format="%Y%m%d %H:%M") - pd.Timedelta(hours=1)
    if not t.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all() or t.iloc[0].hour != 0:
        raise ValueError("Expected uninterrupted forecast days")
    def flux(col):
        change = col.groupby(t.dt.normalize()).diff().where(t.dt.hour != 0, col)
        return change.clip(lower=0) / 3600
    x = pd.DataFrame(dict(ghi=flux(g.VAR169), sky=flux(g.VAR178), temperature=g.VAR167-273.15,
                          cloud=g.VAR164, wind=np.hypot(g.VAR165, g.VAR166), hour=t.dt.hour,
                          season=np.cos(2*np.pi*t.dt.dayofyear/365.25)))
    return x, t


def run(path, out):
    with zipfile.ZipFile(path) as archive:
        data = archive.read("GEFCom2014 Data/GEFCom2014-S_V2.zip")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        predictors = pd.read_csv(z.open("Solar/Task 15/predictors15.csv"), usecols=KEY+WX)
        train = pd.read_csv(z.open("Solar/Task 15/train15.csv"))
        answer = pd.read_csv(z.open("Solar/Solution to Task 15/Solution to Task 15.csv"))
    y = pd.concat([train, answer])
    records = []
    for zone, g in predictors.merge(y, on=KEY, how="left", validate="one_to_one").groupby("ZONEID"):
        g = g.sort_values("TIMESTAMP")
        x, t = features(g)
        fit = (t < "2013-12-31") & g.POWER.notna()
        test = t >= "2014-01-01"
        model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=18, l2_regularization=1,
                                              random_state=17, early_stopping=False)
        model.fit(x[fit], g.POWER[fit])
        pred = model.predict(x[test]).clip(0, 1)
        pred[x.sky[test].to_numpy() == 0] = 0
        reference = pd.concat([g.POWER.shift(24*d) for d in range(2,9)], axis=1).mean(axis=1)
        records.append(pd.DataFrame(dict(zone=zone, start=t[test], actual=g.POWER[test],
                                         weather=pred, reference=reference[test])))
    hourly = pd.concat(records)
    hourly.to_csv(out, index=False, mode="x")
    daily = hourly.groupby(["zone",hourly.start.dt.date])[["actual","weather","reference"]].sum(min_count=24).reset_index()
    for dataset in [hourly,daily]:
        for zone, g in dataset.dropna().groupby("zone"):
            err = g[["weather","reference"]].sub(g.actual,axis=0).abs()
            print(zone,len(g),(100*err.sum()/g.actual.sum()).round(2).tolist(),
                  ((err.weather<=.1*g.actual)&(g.actual>0)).sum(),(g.actual>0).sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
