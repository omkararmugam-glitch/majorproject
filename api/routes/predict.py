"""Prediction endpoints: thin wrappers over ``src.predict`` and ``src.physics_model``.

Out-of-domain input is a VALID result: HTTP 200 with ``in_domain: false``, the reason codes and, on hard
out-of-domain, ``predicted_pmax: null``. 4xx is for malformed requests only; 5xx for genuine faults.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from api import deps
from api.schemas import (ConditionalIn, DayAheadIn, DayProfileIn, DayProfileOut, ErrorOut, ForecastIn, HistoricalIn,
                         OODReason, PhysicsIn, PredictionOut, plain, prediction_out)
from src.config import CFG

router = APIRouter(prefix="/predict", tags=["prediction"])
ERRORS = {422: {"model": ErrorOut, "description": "Malformed input, or a request the function rejects as misuse"},
          404: {"model": ErrorOut, "description": "The requested timestamp or site does not exist"}}


def call(fn: Callable, *a, **kw):
    """Map the pipeline's documented misuse exceptions to 4xx; anything else is a genuine fault (5xx)."""
    from src.predict import ModelRevisionChanged
    try:
        return fn(*a, **kw)
    except ModelRevisionChanged:
        raise HTTPException(503, headers={"Retry-After": "2"},
                            detail={"error": "model_updating", "detail": "Retry after training finishes."}) from None
    except KeyError:                            # a missing key inside the pipeline is a fault, not a client error
        raise
    except LookupError as exc:                  # predict_historical: the timestamp is not in the dataset
        raise HTTPException(404, detail={"error": "not_found", "detail": deps.scrub(str(exc).strip("'\""))})
    except ValueError as exc:                   # untrained horizon, empty history, capacity <= 0, GHI without time
        raise HTTPException(422, detail={"error": "invalid_request", "detail": deps.scrub(str(exc))})


def _require_site(site_id: str) -> None:
    from src.registry import site_metadata
    try:
        site_metadata(site_id)
    except KeyError:
        raise HTTPException(404, detail={"error": "not_found", "detail": f"site {site_id!r} is not registered"})


@router.post("/conditional", response_model=PredictionOut, responses=ERRORS,
             summary="Power for given weather (what-if)")
def conditional(body: ConditionalIn) -> PredictionOut:
    from src.predict import predict_conditional
    _require_site(body.site_id)
    return prediction_out(call(predict_conditional, body.gt, body.temp_mid_avg, body.tamb, body.ws,
                               timestamp=body.timestamp, site_id=body.site_id))


@router.post("/forecast", response_model=PredictionOut, responses=ERRORS,
             summary="PV power forecast (10/30/60 min) from ≥ 50 min of history")
def forecast(body: ForecastIn) -> PredictionOut:
    from src.answer import run_tool
    from src.predict import predict_forecast
    from src.context import for_site
    _require_site(body.site_id)
    if (body.origin is None) == (body.history is None):
        raise HTTPException(422, detail={"error": "invalid_request", "detail": "give exactly one of origin or history"})
    if body.origin is not None:
        spec = {"tool": "predict_forecast", "args": {"origin": body.origin.isoformat(sep=" "),
                                                     "horizon": body.horizon_minutes}}
        return prediction_out(call(run_tool, spec, for_site(body.site_id)))
    hist = pd.DataFrame([r.model_dump() for r in body.history])
    hist[CFG.TIME_COL] = pd.to_datetime(hist[CFG.TIME_COL])
    return prediction_out(call(predict_forecast, hist, body.horizon_minutes, site_id=body.site_id))


@router.post("/historical", response_model=PredictionOut, responses=ERRORS,
             summary="The site's own model's reconstruction for a timestamp in that site's cleaned record")
def historical(body: HistoricalIn) -> PredictionOut:
    from src.predict import predict_historical
    _require_site(body.site_id)
    return prediction_out(call(predict_historical, body.timestamp, site_id=body.site_id))


@router.post("/dayahead", response_model=PredictionOut, responses=ERRORS,
             summary="Day-ahead from forecast weather (unvalidated; Tier 2 error is a lower bound)")
def dayahead(body: DayAheadIn, provider=Depends(deps.weather_provider)) -> PredictionOut:
    from src.predict import predict_dayahead
    return prediction_out(call(predict_dayahead, body.target_datetime, body.latitude, body.longitude, body.tilt,
                               body.azimuth, provider=provider, rated_capacity_w=body.rated_capacity_w,
                               force_physics=body.force_physics))


@router.post("/physics", response_model=PredictionOut, responses=ERRORS,
             summary="PVWatts physics model from site specifications (no training data)")
def physics(body: PhysicsIn) -> PredictionOut:
    from src.physics_model import predict_physics
    kw = {} if body.temp_coefficient is None else {"temp_coefficient": body.temp_coefficient}
    return prediction_out(call(predict_physics, body.gt_or_ghi, body.tamb, body.ws, body.timestamp, body.latitude,
                               body.longitude, body.tilt, body.azimuth, body.rated_capacity_w,
                               irradiance_is_poa=body.irradiance_is_poa, **kw))


def _profile_version(model_name: str, site_id) -> str:
    import pvlib

    from src.physics_model import PHYSICS_MODEL_NAME
    from src.predict import _model, timed_conditional_model
    if not site_id or model_name.startswith(PHYSICS_MODEL_NAME):
        return pvlib.__version__
    return str(_model(timed_conditional_model(), site_id)[1]["model_version"])


@router.post("/day-profile", response_model=DayProfileOut, responses=ERRORS,
             summary="Hourly day-ahead profile with its daily energy AND what that energy excludes")
def day_profile(body: DayProfileIn, provider=Depends(deps.weather_provider)) -> DayProfileOut:
    from src.predict import predict_day_profile
    df = call(predict_day_profile, pd.Timestamp(body.date), body.latitude, body.longitude, body.tilt, body.azimuth,
              provider=provider, rated_capacity_w=body.rated_capacity_w, force_physics=body.force_physics)
    a = df.attrs
    hours = []
    for r in df.to_dict(orient="records"):
        r = plain(r)
        r["ood_reasons"] = [OODReason(x) for x in str(r.get("ood_reasons") or "").split("|") if x]
        r["counted_in_energy"] = bool(r["counted_in_energy"])
        r["timestamp"] = r.pop(CFG.TIME_COL)
        hours.append(r)
    name = a.get("model_name") or "unknown"
    return DayProfileOut(energy=plain(a["energy"]), hours=hours, model_name=name,
                         model_version=_profile_version(name, a.get("site_id")), weather_source=a["weather_source"],
                         site=a.get("site"), site_id=a.get("site_id"), note=a.get("note"), error=a.get("error"))
