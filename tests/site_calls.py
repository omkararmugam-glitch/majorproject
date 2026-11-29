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
