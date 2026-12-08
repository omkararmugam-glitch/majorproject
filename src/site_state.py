"""Site validity state machine, the live-weather eligibility test, and the two output gates.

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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

UNVALIDATED, ACCUMULATING, VALIDATED = "UNVALIDATED", "ACCUMULATING", "VALIDATED"
STATES = (UNVALIDATED, ACCUMULATING, VALIDATED)
ELEVATION_FLAG_M = 400.0                  # requested vs grid-cell elevation: at or above this it is a flag on the card
CLOUD_SPEED_M_S = 10.0                    # typical cloud speed for the decorrelation scale


class ModelSiteMismatch(PermissionError):
    """An attempt to score one site with another site's trained model."""


# --------------------------------------------------------------------------- live weather eligibility
def has_geographic_coordinates(meta: dict) -> bool:
    """Live weather needs a real place: latitude and longitude READ from the file (or corrected by a person). A
    longitude inferred from the irradiance envelope is a clock longitude under the file's time stamps, not a place on
    the map, so a weather service must never be asked about it. Registration by typed-in location no longer exists:
    a site is what a dataset describes."""
    prov = meta.get("field_provenance") or {}
    if meta.get("latitude") is None or meta.get("longitude") is None or meta.get("longitude_is_clock_longitude"):
        return False
    return all((prov.get(k) or {}).get("source") in ("read", "edited") for k in ("latitude", "longitude"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- the state machine
def site_state(site_id: str) -> str:
    """The stored state (site.json ``state``, set with its evidence); otherwise derived from what the site has."""
    from src.registry import site_metadata
    m = site_metadata(site_id)
    if m.get("state") in STATES:
        return m["state"]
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
    elif own_crossover and "rule" in own_crossover:
        # the remote-site evidence rule (src.ingestion.validation): minimum evidence in CONFIG, the model must beat
        # PVWatts and every baseline on this site's own held-out days, with the bootstrap interval below zero
        if own_crossover.get("passes"):
            new, why = VALIDATED, ("own evidence passed: " + own_crossover["rule"]
                                   + f" ({own_crossover.get('n_days')} held-out days, {own_crossover.get('n_rows')} rows)")
        else:
            new, why = ACCUMULATING, ("measured power attached; validation not passed: "
                                      + "; ".join(own_crossover.get("failed") or ["no evidence"]))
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
    """Refuse to score ``site_id`` with a model trained at ``model_site_id``. An unnamed owner is refused too: there is
    no default site whose model could be meant."""
    owner = model_site_id
    if owner != site_id:
        raise ModelSiteMismatch(f"the model trained at {owner!r} may not run on site {site_id!r}: it learned one "
                                "module on one mounting; another site gets the PVWatts chain until it has its own history")


# --------------------------------------------------------------------------- physics chain for live sites
def pvwatts_live(poa, temp_air, wind_speed, meta: dict):
    """PVWatts DC from THIS site's fitted capacity and temperature coefficient (src.ingestion.ladders), with cell
    temperature estimated from air temperature and wind (Faiman, the model of the temperature-coefficient ladder's
    rung 2). No losses term: the fitted capacity is derived from measured power, so it is already net of them. No
    typed or default system parameter is used; a site without a fitted capacity cannot run it."""
    import numpy as np
    import pvlib
    from src.config import CFG
    if not meta.get("rated_capacity_w"):
        raise ValueError("no fitted capacity for this site: the physics chain cannot run")
    poa = np.clip(np.asarray(poa, float), 0, None)
    u0, u1 = CFG.FAIMAN_U0_U1
    t_cell = pvlib.temperature.faiman(poa, np.asarray(temp_air, float), np.asarray(wind_speed, float), u0, u1)
    pdc = pvlib.pvsystem.pvwatts_dc(poa, t_cell, meta["rated_capacity_w"], meta.get("temp_coefficient") or 0.0)
    return np.clip(np.asarray(pdc, float), 0, None), np.asarray(t_cell, float)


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
