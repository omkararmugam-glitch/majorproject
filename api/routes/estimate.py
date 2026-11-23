"""POST /estimate/site — generation estimate for a plant with no data (``src.site_estimate``). Not an agent tool.

200 with ``status: "ok"`` and the estimate, or 200 with ``status: "ambiguous"`` and the candidate places (choose one
and ask again). A weather or geocoding failure is a structured 503, never a partial estimate.
"""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional, Union

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api import deps
from api.schemas import ErrorOut, plain

router = APIRouter(prefix="/estimate", tags=["site estimation"])
UNAVAILABLE = {"weather_unavailable", "weather_incomplete", "geocoding_unavailable"}


class SiteSpecIn(BaseModel):
    location: Union[str, tuple[float, float]] = Field(
        description="Place name ('Pune, Maharashtra' narrows it) or [latitude, longitude]")
    capacity_w: Optional[float] = Field(None, gt=0, description="Nameplate DC watts", allow_inf_nan=False)
    panel_area_m2: Optional[float] = Field(None, gt=0, description="Alternative to capacity", allow_inf_nan=False)
    technology: str = Field("c-Si", description="c-Si | thin film | heterojunction (used only with panel_area_m2)")
    tilt_deg: Optional[float] = Field(None, ge=0, le=90, description="Default |latitude|, capped at 35°")
    azimuth_deg: Optional[float] = Field(None, ge=0, le=360, description="Default 180° north / 0° south of equator")
    system_losses: float = Field(0.14, ge=0, lt=1, description="Soiling, wiring, inverter, mismatch")
    period: Literal["day", "week", "year"] = Field(
        "year", description="day / week: Open-Meteo forecast; year: a recent complete ERA5 year (typical year)")
    start_date: Optional[date] = Field(None, description="day / week only; default tomorrow")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"location": "Jaipur, Rajasthan", "capacity_w": 5000, "period": "year"},
        {"location": [18.52, 73.86], "panel_area_m2": 30, "technology": "heterojunction", "period": "day"}]})


class Assumption(BaseModel):
    name: str
    value: Union[float, str, None]
    unit: str
    source: str = Field(description="user | default | assumed | derived | geocoded")
    why: str = ""


class SiteEstimateOut(BaseModel):
    resolved_location: dict
    daily_energy_kwh: Optional[float]
    monthly_energy_kwh: Optional[dict]
    annual_energy_kwh: Optional[float]
    specific_yield_kwh_per_kwp: Optional[float] = Field(description="Annual kWh per kWp (typical-year period only)")
    assumptions: list[Assumption] = Field(description="Every default used, with its value: show beside the number")
    caveats: list[str]
    expected_accuracy: str
    weather_source: str
    method: str
    period: dict
    hourly_power_w: list[dict]


class EstimateOut(BaseModel):
    status: Literal["ok", "ambiguous"]
    estimate: Optional[SiteEstimateOut] = None
    query: Optional[str] = None
    candidates: Optional[list[dict]] = None
    message: Optional[str] = None


@router.post("/site", response_model=EstimateOut, summary="How much will a plant with no data generate?",
             responses={404: {"model": ErrorOut, "description": "No place of that name"},
                        422: {"model": ErrorOut, "description": "Missing or invalid input (e.g. no capacity or area)"},
                        503: {"model": ErrorOut, "description": "Weather or geocoding service failed: no estimate"}})
def estimate(body: SiteSpecIn):
    from src.site_estimate import EstimateError, LocationCandidates, SiteSpec, estimate_site
    spec = SiteSpec(**body.model_dump(exclude={"period", "start_date"}))
    try:
        got = estimate_site(spec, body.period, body.start_date, provider=deps.estimate_weather_provider())
    except EstimateError as exc:
        status = 503 if exc.code in UNAVAILABLE else 404 if exc.code == "location_not_found" else 422
        return JSONResponse(status_code=status, content={"error": exc.code, "detail": deps.scrub(exc.message)})
    if isinstance(got, LocationCandidates):
        return EstimateOut(status="ambiguous", query=got.query, candidates=plain(got.candidates), message=got.message)
    return EstimateOut(status="ok", estimate=plain(got.to_dict()))
