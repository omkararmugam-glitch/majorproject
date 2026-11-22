"""Registered sites and what is known about each: geometry (inferred or supplied), validity domain, per-regime
expected errors and the forecast horizons that have trained models."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api import deps
from api.schemas import ErrorOut, plain

router = APIRouter(prefix="/sites", tags=["sites"])


def _site(sid: str) -> dict:
    from src.predict import forecast_model
    from src.registry import has_model, load_json, site_dir, site_metadata
    from src.config import CFG
    try:
        m = site_metadata(sid)
    except KeyError:
        raise HTTPException(404, detail={"error": "not_found", "detail": f"site {sid!r} is not registered"})

    def sidecar(name):
        p = site_dir(sid) / f"{name}.json"
        if not p.exists() and sid == CFG.DEFAULT_SITE_ID:
            p = CFG.MODELS_DIR / f"{name}.json"
        return load_json(p) if p.exists() else None

    models = {}
    for name in deps.CONDITIONAL_MODELS + tuple(forecast_model(h) for h in deps.FORECAST_HORIZONS):
        meta = sidecar(name) if has_model(name, sid) else None
        if meta:
            models[name] = {"model_version": meta.get("model_version"), "horizon_minutes": meta.get("horizon_minutes"),
                            "validation_mae_by_regime_w": meta.get("validation_mae_by_regime"),
                            "max_lookback_minutes": meta.get("max_lookback_minutes")}
    env = sidecar("conditional_env") or {}
    timed = sidecar("conditional_env_time") or {}
    tier2 = (timed.get("tier2") or {}).get("reliability_by_input_regime")
    supplied = not (m.get("coordinates_inferred") or m.get("rated_capacity_assumed"))
    return plain({
        "site_id": m.get("site_id", sid), "name": m.get("name"),
        "coordinates": {"latitude": m.get("latitude"), "longitude": m.get("longitude")},
        "tilt": m.get("tilt"), "azimuth": m.get("azimuth"), "utc_offset_hours": m.get("utc_offset_hours"),
        "rated_capacity_w": m.get("rated_capacity_w"),
        "geometry_source": "supplied" if supplied else "inferred",
        "coordinates_inferred": bool(m.get("coordinates_inferred")),
        "rated_capacity_assumed": bool(m.get("rated_capacity_assumed")),
        "validity_domain": env.get("validity_domain"),
        "expected_mae_by_regime_w": {n: v["validation_mae_by_regime_w"] for n, v in models.items()},
        "dayahead_tier2_mae_by_regime_w": tier2 and {k: v.get("mae") for k, v in tier2.items()},
        "forecast_horizons_minutes": sorted(h for h in deps.FORECAST_HORIZONS if forecast_model(h) in models),
        "models": models, "notes": m.get("notes")})


@router.get("", summary="Registered sites with their metadata")
def sites() -> list[dict]:
    from src.registry import list_sites
    return [_site(s) for s in list_sites()]


@router.get("/{site_id}", summary="One site: geometry, validity domain, expected errors, horizons",
            responses={404: {"model": ErrorOut}})
def site(site_id: str) -> dict:
    return _site(site_id)
