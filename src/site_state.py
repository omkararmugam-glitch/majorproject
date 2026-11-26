"""Live sites: registration by location, the site validity state machine, and the two output gates.

State machine, stored on the registry row (``site.json``: ``state`` plus ``state_evidence``)::

    UNVALIDATED    no measured power for this site      -> PVWatts chain only; no MAE, no interval, no calibrated figure
    ACCUMULATING   measured power attached, not past     -> PVWatts chain; residuals collected; observed error is
                   this site's own crossover                reported as OBSERVED, never as expected
    VALIDATED      past this site's own measured         -> its own trained model, intervals, expected error
                   crossover, trained on its own history

The transition to VALIDATED is driven by the site's OWN measured crossover (its trained model beating the PVWatts
chain on its own held-out days), never by a day count. ``hit_2010`` is the only VALIDATED site.

The trained HIT model never runs on another site: ``model_for_site`` returns the site's own model only when the site
is VALIDATED and the model lives in that site's directory; otherwise PVWatts. ``assert_own_model`` raises on any
attempt to score one site with another site's model.

Gates (``permitted``): what a prediction card may assert follows from (site state, weather tier, horizon).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from src.config import CFG

UNVALIDATED, ACCUMULATING, VALIDATED = "UNVALIDATED", "ACCUMULATING", "VALIDATED"
STATES = (UNVALIDATED, ACCUMULATING, VALIDATED)
MOUNTINGS = {   # PVsyst cell-temperature constants as shipped in pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS['pvsyst']
    "open_rack": {"pvsyst": "freestanding", "label": "open rack (free-standing)"},
    "roof_mounted": {"pvsyst": "insulated", "label": "roof-mounted (insulated back)"},
}
# PVWatts module-type temperature coefficients (1/°C). Never the -0.430 %/°C measured for the HIT module at hit_2010.
TECHNOLOGY_GAMMA = {"standard": -0.0037, "premium": -0.0035, "thin_film": -0.0020}
DEFAULT_LOSSES = 0.14                     # PVWatts default system losses
ELEVATION_FLAG_M = 400.0                  # requested vs grid-cell elevation: at or above this it is a flag on the card
CLOUD_SPEED_M_S = 10.0                    # typical cloud speed for the decorrelation scale


class ModelSiteMismatch(PermissionError):
    """An attempt to score one site with another site's trained model."""


# --------------------------------------------------------------------------- registration
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "site"


@dataclass
class ArrayFields:
    """What location cannot tell. Capacity is required; every other field has a visible default, flagged assumed."""
    capacity_kwp: float
    tilt: Optional[float] = None
    azimuth_pvlib: Optional[float] = None
    mounting: Optional[str] = None
    losses: Optional[float] = None
    technology: Optional[str] = None
    assumed: list = field(default_factory=list)

    def resolve(self, latitude: float) -> "ArrayFields":
        if self.capacity_kwp is None or not (isinstance(self.capacity_kwp, (int, float)) and self.capacity_kwp > 0):
            raise ValueError("rated capacity (kWp) is required: nothing can infer it, and there is no default")
        a = list(self.assumed)
        tilt, az, mnt, loss, tech = self.tilt, self.azimuth_pvlib, self.mounting, self.losses, self.technology
        if tilt is None:
            tilt = round(abs(latitude), 1)
            a.append("tilt")
        if az is None:
            az = 180.0 if latitude >= 0 else 0.0              # equator-facing, pvlib convention
            a.append("azimuth")
        if mnt is None:
            mnt = "open_rack"
            a.append("mounting")
        if loss is None:
            loss = DEFAULT_LOSSES
            a.append("losses")
        if tech is None:
            tech = "standard"
            a.append("technology")
        if mnt not in MOUNTINGS:
            raise ValueError(f"mounting must be one of {sorted(MOUNTINGS)}")
        if tech not in TECHNOLOGY_GAMMA:
            raise ValueError(f"technology must be one of {sorted(TECHNOLOGY_GAMMA)}")
        return ArrayFields(float(self.capacity_kwp), float(tilt), float(az), mnt, float(loss), tech, sorted(set(a)))


def register_live_site(place: dict, array: ArrayFields, site_id: Optional[str] = None, name: Optional[str] = None) -> str:
    """Register a site from a geocoding result. Stores the returned coordinates, elevation and timezone; the
    administrative names are labels only, never inputs to the physics. Every new site starts UNVALIDATED."""
    from src.registry import list_sites, register_site
    for k in ("latitude", "longitude"):
        if place.get(k) is None:
            raise ValueError("the place must carry the coordinates the geocoding API returned")
    lat, lon = float(place["latitude"]), float(place["longitude"])
    arr = array.resolve(lat)
    sid = site_id or f"{_slug(place.get('name') or 'site')}_{abs(lat):.2f}_{abs(lon):.2f}".replace(".", "p")
    if sid in list_sites():
        raise ValueError(f"site {sid!r} already exists")
    from src.weather.client import pvlib_to_openmeteo
    tz = place.get("timezone")
    meta = {
        "site_id": sid, "name": name or place.get("name") or sid, "latitude": lat, "longitude": lon,
        "elevation_m": place.get("elevation"), "timezone": tz, "utc_offset_hours": _standard_offset(tz, lon),
        "label": ", ".join(str(x) for x in (place.get("name"), place.get("admin1"), place.get("country")) if x),
        "country_code": place.get("country_code"), "geocoding_id": place.get("id"),
        "coordinates_source": "Open-Meteo geocoding API (returned coordinates; no administrative name is used as input)",
        "tilt": arr.tilt, "azimuth": arr.azimuth_pvlib, "azimuth_openmeteo": pvlib_to_openmeteo(arr.azimuth_pvlib),
        "rated_capacity_w": arr.capacity_kwp * 1000.0, "rated_capacity_assumed": False,
        "mounting": arr.mounting, "system_losses": arr.losses, "technology": arr.technology,
        "temp_coefficient": TECHNOLOGY_GAMMA[arr.technology], "assumed": arr.assumed,
        "coordinates_inferred": False, "live_site": True, "state": UNVALIDATED,
        "state_evidence": {"set_at": _now(), "reason": "new site: no measured power"},
    }
    register_site(sid, meta)
    return sid


def _standard_offset(tz: Optional[str], lon: float) -> float:
    if tz:
        try:
            from zoneinfo import ZoneInfo
            offs = [datetime(2025, m, 15, tzinfo=ZoneInfo(tz)).utcoffset().total_seconds() / 3600 for m in (1, 7)]
            return min(offs)
        except Exception:
            pass
    return round(lon / 15 * 2) / 2


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- the state machine
def site_state(site_id: str) -> str:
    """The stored state; ``hit_2010`` is VALIDATED by its measured crossover (Part A learning curve, physics chain)."""
    from src.registry import site_metadata
    m = site_metadata(site_id)
    if m.get("state") in STATES:
        return m["state"]
    if site_id == CFG.DEFAULT_SITE_ID:
        return VALIDATED
    from src.registry import has_model
    return ACCUMULATING if has_model("conditional_env_time", site_id) else UNVALIDATED


def transition(site_id: str, *, measured_power_attached: bool, own_crossover: Optional[dict] = None) -> str:
    """Recompute and store the state from the site's own evidence.

    ``own_crossover`` = {"trained_mae": ..., "physics_mae": ..., "n_days": ...} measured on THIS site's held-out days.
    VALIDATED only if the site's own trained model beats the PVWatts chain there; no day count is consulted.
    """
    from src.registry import register_site, site_metadata
    m = site_metadata(site_id)
    if not measured_power_attached:
        new, why = UNVALIDATED, "no measured power"
    elif own_crossover and own_crossover.get("trained_mae") is not None and own_crossover.get("physics_mae") is not None \
            and own_crossover["trained_mae"] < own_crossover["physics_mae"]:
        new, why = VALIDATED, (f"own crossover reached: trained MAE {own_crossover['trained_mae']:.2f} W < PVWatts "
                               f"{own_crossover['physics_mae']:.2f} W on this site's held-out days")
    else:
        new, why = ACCUMULATING, "measured power attached; this site's own crossover not reached"
    m.update(state=new, state_evidence={"set_at": _now(), "reason": why, "own_crossover": own_crossover})
    register_site(site_id, m)
    return new


def model_for_site(site_id: str) -> str:
    """'own:<model>' for a VALIDATED site with its own trained model, else 'pvwatts'. Never another site's model."""
    from src.registry import has_model
    if site_state(site_id) == VALIDATED and has_model("conditional_env_time", site_id):
        return "own:conditional_env_time"
    return "pvwatts"


def assert_own_model(site_id: str, model_site_id: Optional[str]) -> None:
    """Refuse to score ``site_id`` with a model trained at ``model_site_id`` (None = the default site's model)."""
    owner = model_site_id or CFG.DEFAULT_SITE_ID
    if owner != site_id:
        raise ModelSiteMismatch(f"the model trained at {owner!r} may not run on site {site_id!r}: it learned one "
                                "module on one mounting; another site gets the PVWatts chain until it has its own history")


# --------------------------------------------------------------------------- physics chain for live sites
def pvwatts_live(poa, temp_air, wind_speed, meta: dict):
    """PVWatts DC x (1 - losses) with PVsyst cell temperature for the site's mounting and its technology's
    temperature coefficient (all from the registry row; assumed ones are flagged there)."""
    import numpy as np
    import pvlib
    params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["pvsyst"][MOUNTINGS[meta["mounting"]]["pvsyst"]]
    poa = np.clip(np.asarray(poa, float), 0, None)
    t_cell = pvlib.temperature.pvsyst_cell(poa, np.asarray(temp_air, float), np.asarray(wind_speed, float), **params)
    pdc = pvlib.pvsystem.pvwatts_dc(poa, t_cell, meta["rated_capacity_w"], meta["temp_coefficient"])
    return np.clip(np.asarray(pdc, float) * (1 - meta["system_losses"]), 0, None), np.asarray(t_cell, float)


# --------------------------------------------------------------------------- gates
def decorrelation(d_m: float, tau_s: float, v_m_s: float = CLOUD_SPEED_M_S) -> float:
    """rho = (1 + d / (tau v))^-1: the correlation of irradiance averaged over tau at two points d apart."""
    return 1.0 / (1.0 + d_m / (tau_s * v_m_s))


def decorrelation_scale_m(tau_s: float, v_m_s: float = CLOUD_SPEED_M_S) -> float:
    return tau_s * v_m_s


@dataclass
class Permission:
    point_value: bool                 # an uncalibrated physics estimate (UNVALIDATED) or a calibrated value
    point_value_label: str
    expected_error: bool
    interval: bool
    sizing_or_financial: bool
    fault_detection: bool
    horizon_allowed: bool
    refusals: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def permitted(state: str, tier: str, horizon_min: Optional[int], remote: bool) -> Permission:
    """What a card may assert for (site state, weather tier, horizon). ``remote`` = weather from a grid cell or a
    satellite pixel rather than on-site sensors."""
    validated = state == VALIDATED
    refusals, notes = [], []
    if not validated:
        refusals += ["expected error: needs this site's own validated history",
                     "prediction interval: needs calibration residuals from this site",
                     "reserve or storage sizing, and any financial commitment: no calibrated figure exists",
                     "fault or soiling detection: needs a healthy baseline trained on this array; the residual-as-fault "
                     "property belongs to the hit_2010 model, not to PVWatts"]
        notes.append("Directional guidance only: the shape of the day, the hour of peak output, thermal derating, "
                     "clear versus cloudy, and tilt sensitivity.")
    if state == ACCUMULATING:
        notes.append("Errors shown are observed on this site so far, not expected errors.")
    if str(tier) == "3":
        notes.append("Tier 3 (forecast weather) error is NOT quantified: archived forecast runs do not reach 2010, so "
                     "it cannot be measured against our record. The only measured tier penalty is Tier 1 -> Tier 2 "
                     "(4.6x).")
    h_ok = True
    if remote and horizon_min is not None and horizon_min < 60:
        h_ok = False
        refusals.append(f"sub-hourly horizon ({horizon_min} min) at a remote site: irradiance decorrelates. rho = "
                        f"(1 + d/(tau v))^-1; at v = {CLOUD_SPEED_M_S:g} m/s a {horizon_min}-min average corresponds to "
                        f"~{decorrelation_scale_m(horizon_min * 60) / 1000:.1f} km, and half a 5 km pixel away rho = "
                        f"{decorrelation(2500, horizon_min * 60):.2f}. No grid resolution fixes this.")
    return Permission(point_value=h_ok, point_value_label="calibrated" if validated else "physics estimate, uncalibrated",
                      expected_error=validated and h_ok, interval=validated and h_ok, sizing_or_financial=validated,
                      fault_detection=validated and not remote, horizon_allowed=h_ok, refusals=refusals, notes=notes)


def elevation_flag(requested_m: Optional[float], grid_m: Optional[float]) -> Optional[str]:
    if requested_m is None or grid_m is None or not all(map(math.isfinite, (requested_m, grid_m))):
        return None
    d = grid_m - requested_m
    if abs(d) >= ELEVATION_FLAG_M:
        return (f"grid cell is {abs(d):.0f} m {'higher' if d > 0 else 'lower'} than the site: its air temperature is "
                f"about {abs(d) * 0.0065:.1f} °C off by the standard lapse rate (downscaling is disabled)")
    return None
