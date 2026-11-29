"""Tests that exercise one registered site name it here, once. There is no default site in the code: every call below
passes the site explicitly (its id, or its own registered geometry read from its site.json)."""
from __future__ import annotations

from functools import lru_cache

SITE = "hit_2010"          # the site these tests' assertions were written against (its trained models are on disk)


@lru_cache(maxsize=1)
def geometry() -> dict:
    from src.registry import site_metadata
    m = site_metadata(SITE)
    return {k: m[k] for k in ("latitude", "longitude", "tilt", "azimuth")}


def ctx():
    from src.context import for_site
    return for_site(SITE)


def predict_conditional(*a, **k):
    from src import predict
    return predict.predict_conditional(*a, **{"site_id": SITE, **k})


def predict_forecast(*a, **k):
    from src import predict
    return predict.predict_forecast(*a, **{"site_id": SITE, **k})


def predict_historical(*a, **k):
    from src import predict
    return predict.predict_historical(*a, **{"site_id": SITE, **k})


def predict_dayahead(*a, **k):
    from src import predict
    return predict.predict_dayahead(*a, **{**geometry(), **k})


def predict_day_profile(*a, **k):
    from src import predict
    return predict.predict_day_profile(*a, **{**geometry(), **k})


def run_tool(spec, c=None):
    from src.answer import run_tool as rt
    return rt(spec, c or ctx())


def register_ingested(site_id: str, latitude: float, longitude: float, timezone: str, utc_offset_hours: float,
                      capacity_w: float, gamma: float, tilt: float = 20.0, azimuth: float = 180.0) -> str:
    """A site.json as the ingestion graph writes it for a file that STATES its coordinates: coordinates read, capacity
    and temperature coefficient fitted. (There is no registration by typed-in location: a site is what a dataset
    describes.) The caller points the registry at a temporary directory."""
    from src.registry import register_site
    read = {"source": "read", "method": "columns in the file"}
    fitted = {"source": "fitted", "method": "STC extrapolation"}
    register_site(site_id, {
        "name": site_id, "latitude": latitude, "longitude": longitude, "timezone": timezone,
        "utc_offset_hours": utc_offset_hours, "tilt": tilt, "azimuth": azimuth, "rated_capacity_w": capacity_w,
        "temp_coefficient": gamma, "longitude_is_clock_longitude": False, "measured_record": True,
        "field_provenance": {"latitude": {"value": latitude, **read}, "longitude": {"value": longitude, **read},
                             "tilt": {"value": tilt, **read}, "azimuth": {"value": azimuth, **read},
                             "rated_capacity_w": {"value": capacity_w, **fitted},
                             "temp_coefficient": {"value": gamma, **fitted}}})
    return site_id
