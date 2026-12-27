"""Measure fixed cached-weather inference and preserve values for equality checks."""
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from src.tomorrow import forecast_day
from src.weather import client, WeatherUnavailable
out=Path("../App-Speed-Audit")
def cached(url,params,path):
    if path is None or not path.exists():
        raise WeatherUnavailable("Offline benchmark requires an existing weather response")
    return client._validate_weather(json.loads(path.read_text(encoding="utf8")),params)
times=[]
with patch.object(client,"get_json",cached):
    for _ in range(5):
        t=time.perf_counter()
        result=forecast_day("03_colorado_forecast_pvdaq_4_ec4601d1",
            day=pd.Timestamp("2026-12-19").date(),now=pd.Timestamp("2026-12-18T10:52Z"))
        times.append(round(1000*(time.perf_counter()-t),2))
label=sys.argv[1]
values=result[["predicted_power_w","interval_low","interval_high"]].to_numpy()
if label=="before":
    np.save(out/"forecast_values_before.npy",values)
else:
    original=np.load(out/"forecast_values_before.npy")
    assert np.array_equal(values,original,equal_nan=True)
report=dict(all_times_ms=times,warm_median_ms=float(np.median(times[1:])),
            rows=len(result),external_requests=0,identical_to_before=(label!="before"))
(out/f"forecast_cpu_{label}.json").write_text(json.dumps(report,indent=2))
print(report)

