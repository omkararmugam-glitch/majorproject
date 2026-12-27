"""Local workflow timing with actual files and cached weather, never external requests."""
from pathlib import Path
import json
import os
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.components import activity, forecast_view, site_outlook, weather_retry
from src.ingestion.pipeline import read, analyse
from src import privacy
from src.tomorrow import forecast_day
from src.weather import client, WeatherUnavailable

out=Path("../App-Speed-Audit")
results={}
def timed(fn):
    start=time.perf_counter()
    value=fn()
    return value,round(1000*(time.perf_counter()-start),2)
for name in ["03_Colorado_Forecast_PVDAQ_4.xlsx"]:
    file=Path("../GridMind-Real-Solar")/name
    upload,ms=timed(lambda:analyse(read(file.read_bytes(),file.name),file.stem))
    assert not upload.refusal, upload.refusal
    results["datahub_intake"]=dict(ms=ms,input_rows=len(upload.choice.frame),retained_rows=len(upload.state["clean"]),
                                   trainable=int(upload.state["clean"].is_trainable.sum()),tier=upload.tier.tier)
sid="03_colorado_forecast_pvdaq_4_ec4601d1"
with tempfile.TemporaryDirectory() as folder:
    with patch.dict(os.environ,{activity.DB_ENV:str(Path(folder)/"activity.db")}):
        start=pd.Timestamp.now(tz="Etc/GMT+7").ceil("h")
        site_outlook._local.clear()
        revision=forecast_view.model_revision(sid)
        (frame,last),cold=timed(lambda:site_outlook._local(sid,start,revision))
        times=[]
        for _ in range(8):
            (_, _),ms=timed(lambda:site_outlook._local(sid,start,revision))
            times.append(ms)
        assert len(frame)==720 and np.isfinite(frame.kWh).all() and frame.kWh.ge(0).all()
        results["site_outlook"]=dict(cold_ms=cold,warm_p95_ms=float(np.percentile(times,95)),rows=len(frame),
                                     external_requests=0)
    calls=[]
    now=[100.]
    with patch.object(weather_retry.st,"session_state",{}),patch.object(privacy,"FILE",Path(folder)/"privacy.json"), \
         patch.object(privacy,"mode",return_value="always"),patch.object(weather_retry.time,"monotonic",side_effect=lambda:now[0]):
        def offline():
            calls.append(1)
            time.sleep(.05)
            raise WeatherUnavailable("Simulated connection failure")
        runs=[]
        for _ in range(4):
            t=time.perf_counter()
            try:weather_retry.call("same_request",offline)
            except WeatherUnavailable:pass
            runs.append(round(1000*(time.perf_counter()-t),2))
        assert len(calls)==1
        results["failure_retries"]=dict(simulated_failure_ms=50,attempt_times_ms=runs,
                                       external_calls=0,simulated_calls=len(calls))
def cached_only(url,params,path):
    if path is None or not path.exists():
        raise WeatherUnavailable("No archived response for the requested issue. Audit will not access the network.")
    return client._validate_weather(json.loads(path.read_text(encoding="utf8")),params)
with patch.object(client,"get_json",cached_only):
    try:
        forecast,cold=timed(lambda:forecast_day(sid,day=pd.Timestamp("2026-12-19").date(),
                                               now=pd.Timestamp("2026-12-18T10:52Z")))
        assert len(forecast)==96 and not forecast.predicted_power_w.dropna().lt(0).any()
        results["forecast_cached_weather"]=dict(ms=cold,rows=len(forecast),statuses=forecast.status.value_counts().to_dict(),
                                available_energy_kwh=float(forecast.predicted_power_w.sum()/4000),external_requests=0)
    except WeatherUnavailable as exc:
        results["forecast_cached_weather"]=dict(checked=False,reason=str(exc),external_requests=0)
(out/"workflow_checks.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))

