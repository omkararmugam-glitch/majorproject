"""Pydantic models mirroring ``src/contracts.py`` and the agent's output. Conversion happens here, at the boundary:
the frozen dataclasses stay dataclasses.

Serialisation rules that clients rely on:

* ``predicted_pmax``, ``expected_mae`` and ``prediction_interval`` are always PRESENT. On hard out-of-domain they are
  JSON ``null``, never omitted, never ``0`` and never the string ``"None"``.
* Enums (``PredictionMode``, ``OODReason``, ``WeatherSource``, ``EvidenceType``, abstention codes) are their string
  values.
* Every prediction carries ``model_name``, ``model_version`` and ``weather_source``.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.abstain import CODES
from src.contracts import HARD_OOD_REASONS, SOFT_OOD_REASONS, OODReason, PredictionMode, PredictionResult, WeatherSource
from src.evidence import EvidenceType

AbstentionCode = Enum("AbstentionCode", {c: c for c in CODES}, type=str)
AbstentionCode.__doc__ = "Abstention reason codes (src.abstain.CODES)."

Finite = dict(allow_inf_nan=False)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Open(BaseModel):
    """Typed where clients need types; every other field of the pipeline's record passes through unchanged."""
    model_config = ConfigDict(extra="allow")


def plain(v: Any) -> Any:
    """numpy / pandas / enum / tuple / NaN -> JSON-native values (NaN and inf become null)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [plain(x) for x in v]
    if hasattr(v, "isoformat"):
        return None if str(v) == "NaT" else v.isoformat()
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return v


# --------------------------------------------------------------------------- prediction output
class FeatureVectorOut(Strict):
    gt: Optional[float] = Field(description="Plane-of-array irradiance, W/m²")
    temp_mid_avg: Optional[float] = Field(description="Module temperature, °C")
    tamb: Optional[float] = Field(description="Ambient air temperature, °C")
    ws: Optional[float] = Field(description="Wind speed, m/s")
    timestamp: Optional[datetime] = None
    extras: dict = {}


class PredictionOut(Strict):
    """Mirror of ``src.contracts.PredictionResult`` plus ``ood_tier``, derived from ``ood_reasons``."""
    predicted_pmax: Optional[float] = Field(
        description="Watts. null on HARD out-of-domain: the system refused to predict (not zero output).")
    mode: PredictionMode
    horizon_minutes: int
    inputs: FeatureVectorOut
    model_name: str
    model_version: str
    in_domain: bool
    ood_reasons: list[OODReason]
    ood_tier: str = Field(description="none | soft (number given, error unvalidated) | hard (no number)")
    expected_mae: Optional[float] = Field(description="Watts; null on HARD out-of-domain")
    prediction_interval: Optional[tuple[float, float]] = Field(description="(low, high) W; null on HARD out-of-domain")
    regime: Optional[str]
    feature_contributions: Optional[dict]
    notes: list[str] = Field(description="Prose only. Decisions are in the structured fields.")
    expected_mae_extrapolated: bool = Field(description="True on SOFT out-of-domain: error figures borrowed")
    used_fallback: bool
    fallback_reason: Optional[str]
    in_sample: Optional[bool]
    measured_actual_available: Optional[bool]
    observed_pmax: Optional[float]
    weather_source: WeatherSource


def prediction_out(r: PredictionResult) -> PredictionOut:
    reasons = [OODReason(x) for x in r.ood_reasons]
    tier = "hard" if set(reasons) & HARD_OOD_REASONS else "soft" if set(reasons) & SOFT_OOD_REASONS else "none"
    x = r.inputs
    return PredictionOut(
        predicted_pmax=plain(r.predicted_pmax), mode=r.mode, horizon_minutes=int(r.horizon_minutes),
        inputs=FeatureVectorOut(gt=plain(x.gt), temp_mid_avg=plain(x.temp_mid_avg), tamb=plain(x.tamb), ws=plain(x.ws),
                                timestamp=x.timestamp, extras=plain(x.extras or {})),
        model_name=r.model_name, model_version=str(r.model_version), in_domain=bool(r.in_domain), ood_reasons=reasons,
        ood_tier=tier, expected_mae=plain(r.expected_mae),
        prediction_interval=None if r.prediction_interval is None else tuple(plain(list(r.prediction_interval))),
        regime=r.regime, feature_contributions=plain(r.feature_contributions), notes=[str(n) for n in r.notes],
        expected_mae_extrapolated=bool(r.expected_mae_extrapolated), used_fallback=bool(r.used_fallback),
        fallback_reason=r.fallback_reason, in_sample=r.in_sample, measured_actual_available=r.measured_actual_available,
        observed_pmax=plain(r.observed_pmax), weather_source=WeatherSource(r.weather_source))


# --------------------------------------------------------------------------- prediction requests
class ConditionalIn(Strict):
    gt: float = Field(description="Plane-of-array irradiance, W/m² (validated domain ≥ 100)", **Finite)
    temp_mid_avg: Optional[float] = Field(None, description="Module temperature, °C", **Finite)
    tamb: Optional[float] = Field(None, description="Ambient air temperature, °C", **Finite)
    ws: Optional[float] = Field(None, description="Wind speed, m/s", **Finite)
    timestamp: Optional[datetime] = Field(None, description="Optional: selects the time-aware model")
    site_id: str = Field(description="The registered site whose own model and record are used (GET /sites). "
                                     "Required: there is no default site")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"site_id": "hit_2010", "gt": 800, "temp_mid_avg": 50, "tamb": 32, "ws": 2.5},
        {"site_id": "hit_2010", "gt": 50, "temp_mid_avg": 20, "tamb": 18, "ws": 1.0}]})


class HistoryRow(Open):
    timestamp: datetime
    irradiance: Optional[float] = None
    power: Optional[float] = None


class ForecastIn(Strict):
    site_id: str = Field(description="The registered site whose own model and record are used (GET /sites). "
                                     "Required: there is no default site")
    horizon_minutes: int = Field(description="Trained horizons only: 10, 30 or 60")
    origin: Optional[datetime] = Field(None, description="A time in the site's cleaned record; its same-day history")
    history: Optional[list[HistoryRow]] = Field(
        None, description="Or supply history rows yourself (canonical columns; ≥ 50 min of 10-min rows before t)")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"site_id": "hit_2010", "origin": "2010-05-14 12:00", "horizon_minutes": 30}]})


class HistoricalIn(Strict):
    site_id: str = Field(description="The registered site whose own model and record are used (GET /sites). "
                                     "Required: there is no default site")
    timestamp: datetime = Field(description="A timestamp present in the site's cleaned record")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"site_id": "hit_2010", "timestamp": "2010-05-14 12:00"}]})


class SiteGeometry(Strict):
    latitude: Optional[float] = Field(None, ge=-90, le=90, **Finite)
    longitude: Optional[float] = Field(None, ge=-180, le=180, **Finite)
    tilt: Optional[float] = Field(None, ge=0, le=90, **Finite)
    azimuth: Optional[float] = Field(None, ge=0, le=360, **Finite)
    rated_capacity_w: Optional[float] = Field(None, gt=0, description="Needed for the physics fallback", **Finite)
    force_physics: bool = False


class DayAheadIn(SiteGeometry):
    target_datetime: datetime = Field(description="Naive = site local standard time (UTC+5:30)")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"target_datetime": "2026-11-24 12:30"}]})


class DayProfileIn(SiteGeometry):
    date: date
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"date": "2026-11-24"}]})


class PhysicsIn(Strict):
    gt_or_ghi: float = Field(description="GHI (W/m²), or plane-of-array irradiance if irradiance_is_poa", **Finite)
    tamb: float = Field(**Finite)
    ws: float = Field(**Finite)
    timestamp: Optional[datetime] = Field(None, description="Required unless irradiance_is_poa")
    latitude: float = Field(ge=-90, le=90, **Finite)
    longitude: float = Field(ge=-180, le=180, **Finite)
    tilt: float = Field(ge=0, le=90, **Finite)
    azimuth: float = Field(ge=0, le=360, **Finite)
    rated_capacity_w: float = Field(gt=0, **Finite)
    temp_coefficient: Optional[float] = Field(None, description="Per °C; default the pipeline's", **Finite)
    irradiance_is_poa: bool = False
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"gt_or_ghi": 700, "tamb": 30, "ws": 2, "irradiance_is_poa": True, "latitude": 28.6, "longitude": 77.2,
         "tilt": 25, "azimuth": 180, "rated_capacity_w": 205}]})


class EnergyOut(Strict):
    wh: Optional[float] = Field(description="Daily energy over the COUNTED hours only; null if unavailable")
    excludes: str = Field(description="What the figure omits. Never display wh without it.")
    hours_counted: int
    hours_excluded: int


class ProfileHour(Strict):
    timestamp: Optional[datetime]
    irradiance: Optional[float]
    ambient_temp: Optional[float]
    wind_speed: Optional[float]
    module_temp: Optional[float]
    predicted_pmax: Optional[float] = Field(description="null for excluded (hard out-of-domain) hours")
    in_domain: Optional[bool]
    ood_reasons: list[OODReason]
    expected_mae: Optional[float]
    interval_low: Optional[float]
    interval_high: Optional[float]
    lead_minutes: Optional[int]
    counted_in_energy: bool


class DayProfileOut(Strict):
    energy: EnergyOut
    hours: list[ProfileHour]
    model_name: str
    model_version: str
    weather_source: WeatherSource
    site: Optional[str] = None
    site_id: Optional[str] = None
    note: Optional[str] = None
    error: Optional[str] = Field(None, description="Set when no profile could be made (e.g. forecast unavailable)")


# --------------------------------------------------------------------------- ask
class AskIn(Strict):
    question: str = Field(min_length=1, max_length=1000)
    site_id: Optional[str] = Field(None, description="The registered site the question is about (GET /sites). "
                                                     "Omitted: answered from the shared corpus only; no site default")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"question": "How many rows did cleaning flag as ratio_low (output far below expectation)?"},
        {"question": "What is the capital of France?"}]})


class EvidenceOut(Open):
    evidence_id: str
    type: EvidenceType
    content: str
    source_ref: str
    tier: Optional[int] = None
    retrieval_score: Optional[float] = None
    raw: dict = {}


class SentenceOut(Open):
    text: str
    evidence_ids: list[str]
    type: Optional[str] = None
    verdict: Optional[str] = None
    supported_by: Optional[str] = None


class ConfidenceOut(Open):
    score: Optional[float] = None
    bucket: Optional[str] = None
    components: dict = {}
    weights_used: dict = {}


class AnswerOut(Open):
    """``src.answer.Answer.to_dict()``: every field, including attempts (claims and verdicts), gates and policy."""
    question: str
    status: str = Field(description="answered | abstained")
    text: str
    final_sentences: list[SentenceOut]
    abstain_code: Optional[AbstentionCode] = None
    abstain_reason: str = ""
    abstention: Optional[dict] = None
    partial: bool = False
    missing: str = ""
    confidence: ConfidenceOut
    evidence: list[EvidenceOut]
    attempts: list[dict] = Field(description="Each draft with its claims and verdicts (supporting evidence ids)")


class TraceStep(Open):
    node: str
    latency_s: float


class LLMCall(Strict):
    purpose: str
    cached: bool
    api_attempts: int
    tokens_in: int
    tokens_out: int
    latency_s: float
    error: Optional[str] = None


class AskOut(Strict):
    answer: AnswerOut
    routing: dict = Field(description="Route, capabilities, rationale, grounded tool arguments")
    trace: list[TraceStep] = Field(description="Executed nodes in order, with per-node latency")
    tool_errors: list[str]
    retries: int
    total_s: float
    llm_calls: list[LLMCall]
    api_attempts: int = Field(description="Calls charged to today's budget by this request (cache hits are free)")
    model_name: str = Field(description="LLM used for routing and synthesis")
    model_version: str = Field(description="Git tree id of the frozen src/ that produced this answer")


class ErrorOut(BaseModel):
    error: str
    detail: str
    model_config = ConfigDict(extra="allow")
