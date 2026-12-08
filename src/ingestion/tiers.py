"""Capability tiers: what an uploaded file can support, decided from what it MEASURES, before any number is shown.

    T0  power (or energy) only                      structural cleaning, baselines (persistence, hour-of-day climatology)
    T1  + irradiance                                + physics-based cleaning, own performance model, intervals, PVWatts
    T2  + temperature and/or wind                   + the thermal term and the full feature set
    T3  T2 + forecast weather usable for the site   + day-ahead (a forecast; its error is not measured)

Tiers are nested: each needs everything below it. The tier is a property of the FILE plus two facts about the site
(real coordinates, and a forecast source that serves them); it is never borrowed from another site.

Every output carries a decision: ``available`` (the tier supports it and the data allowed it), ``refused`` (the tier
does not support it: the reason names the missing measurement), or ``not available`` (the tier supports it but THIS
record did not, e.g. too few clean calibration rows for an interval: the reason says which test failed). The UI and the
pipeline read the same record, so a refused output is never computed and never shown as a number.

No value here is fitted or remembered from another dataset; the only inputs are the confirmed mapping, the cleaned
record's own counts and the site's own metadata.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, POWER, TIMESTAMP, WIND_SPEED

T0, T1, T2, T3 = "T0", "T1", "T2", "T3"
TIERS = (T0, T1, T2, T3)
LABEL = {T0: "power only", T1: "power + irradiance", T2: "power + irradiance + temperature / wind",
         T3: "T2 + forecast weather for the site"}

# the outputs a tier is judged on, in the order the UI lists them
OUTPUTS = ("baselines", "structural_cleaning", "physics_cleaning", "own_model", "thermal_term", "pvwatts_comparison",
           "intervals", "day_ahead")
OUTPUT_LABEL = {"baselines": "Baselines (persistence, hour-of-day climatology)",
                "structural_cleaning": "Structural cleaning (timestamps, duplicates, sentinels, units)",
                "physics_cleaning": "Physics-based cleaning (irradiance limits, performance ratio)",
                "own_model": "Own performance model", "thermal_term": "Thermal term (temperature in the model)",
                "pvwatts_comparison": "PVWatts physics comparison", "intervals": "Prediction intervals",
                "day_ahead": "Day-ahead forecast"}
# the lowest tier at which each output is supported, and the measurement that a lower tier lacks
NEEDS = {"baselines": (T0, ""), "structural_cleaning": (T0, ""),
         "physics_cleaning": (T1, "an irradiance column: every physical check of power compares it with irradiance"),
         "own_model": (T1, "an irradiance column: the performance model maps measured irradiance to power"),
         "thermal_term": (T2, "a module or ambient temperature column"),
         "pvwatts_comparison": (T1, "an irradiance column: PVWatts turns irradiance into power"),
         "intervals": (T1, "a performance model: intervals are calibrated on its residuals"),
         "day_ahead": (T3, "real coordinates and a forecast weather source serving them (a forecast drives the "
                           "model with forecast irradiance and temperature)")}

AVAILABLE, REFUSED, NOT_AVAILABLE = "available", "refused", "not available"


@dataclass
class Capability:
    output: str
    label: str
    decision: str                   # available | refused | not available
    reason: str = ""


@dataclass
class TierRecord:
    tier: str
    label: str
    measured: dict                  # canonical field -> source column (or None)
    why: str                        # one sentence: why THIS tier
    next_tier: Optional[str]
    next_needs: str                 # what the file would need to reach the next tier
    capabilities: list = field(default_factory=list)
    t3_check: dict = field(default_factory=dict)   # {"coordinates": ..., "forecast": ..., "decided": bool}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["capabilities"] = [asdict(c) if isinstance(c, Capability) else c for c in self.capabilities]
        return d

    def decision(self, output: str) -> str:
        return next((c.decision if isinstance(c, Capability) else c["decision"]) for c in self.capabilities
                    if (c.output if isinstance(c, Capability) else c["output"]) == output)

    def allows(self, output: str) -> bool:
        return self.decision(output) == AVAILABLE


def measured_fields(columns: dict) -> dict:
    """canonical -> source column, for the fields a tier is decided on."""
    return {c: columns.get(c) for c in (TIMESTAMP, POWER, IRRADIANCE, MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)}


def file_tier(columns: dict, dropped: tuple = ()) -> str:
    """The tier the FILE supports (T0..T2): from the confirmed mapping, minus features the intake dropped as unusable."""
    have = {c for c, s in columns.items() if s and c not in dropped}
    if POWER not in have or TIMESTAMP not in have:
        raise ValueError("no tier: a tier needs a timestamp and a power (or energy) column")
    if IRRADIANCE not in have:
        return T0
    if have & {MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED}:
        return T2
    return T1


def t3_check(meta: Optional[dict], forecast: Optional[dict]) -> dict:
    """Does a forecast weather source serve this site? Needs coordinates that are a real place (read from the file or
    entered by a person, src.site_state.has_geographic_coordinates) and a forecast answer for them.

    ``forecast``: ``{"ok": bool, "detail": str}`` from a source-horizon query, or None when none was made: then T3 is
    NOT decided (stated, never assumed either way)."""
    from src.site_state import has_geographic_coordinates
    coords = bool(meta) and has_geographic_coordinates(meta)
    out = {"coordinates": coords, "forecast": None, "decided": False, "detail": ""}
    if not coords:
        out.update(decided=True, detail="no coordinates read from the file or confirmed by a person: no weather "
                                        "source is asked about a guessed place")
        return out
    if forecast is None:
        out["detail"] = "coordinates confirmed; the forecast source was not queried in this run"
        return out
    out.update(forecast=bool(forecast.get("ok")), decided=True, detail=str(forecast.get("detail", "")))
    return out


def classify(columns: dict, *, dropped: tuple = (), meta: Optional[dict] = None, forecast: Optional[dict] = None,
             signal: Optional[dict] = None, trained: Optional[bool] = None) -> TierRecord:
    """The tier and every output's decision.

    ``columns``: the confirmed mapping (canonical -> source column). ``dropped``: features the intake made unusable.
    ``meta``: the site's metadata (coordinates and their provenance), for T3. ``forecast``: a forecast-source answer
    (see ``t3_check``). ``signal``: ``src.quality.training_signal`` on the cleaned record, when it has been computed:
    it can make a supported output ``not available`` for THIS record. ``trained``: whether a model was trained."""
    tier = file_tier(columns, dropped)
    t3 = t3_check(meta, forecast) if tier == T2 else {"coordinates": None, "forecast": None, "decided": True,
                                                       "detail": "T3 needs T2 first"}
    if tier == T2 and t3["decided"] and t3["forecast"]:
        tier = T3
    rank = TIERS.index(tier)
    caps = []
    for out in OUTPUTS:
        low, lacks = NEEDS[out]
        if TIERS.index(low) > rank:
            why = f"needs {LABEL[low]} ({low}): this file lacks {lacks}"
            if out == "day_ahead" and tier == T2:
                why = f"needs T3: {t3['detail']}"
            caps.append(Capability(out, OUTPUT_LABEL[out], REFUSED, why))
            continue
        decision, why = AVAILABLE, ""
        if out in ("own_model", "intervals") and signal is not None and not signal.get("allowed"):
            decision, why = NOT_AVAILABLE, signal.get("refusal") or "the training signal test failed"
        elif out in ("own_model", "intervals") and trained is False:
            decision, why = NOT_AVAILABLE, "no model was trained on this record"
        if out == "day_ahead":
            why = "a forecast: its error is not measured (no archived forecast for this site's own record)"
        caps.append(Capability(out, OUTPUT_LABEL[out], decision, why))
    have = {c for c, s in columns.items() if s and c not in dropped}
    why = {T0: "the file has a timestamp and power but no usable irradiance column",
           T1: "the file has power and irradiance but no usable temperature or wind column",
           T2: "the file has power, irradiance and " + ", ".join(sorted(have & {MODULE_TEMP, AMBIENT_TEMP,
                                                                               WIND_SPEED})).replace("_", " "),
           T3: "T2, with confirmed coordinates and a forecast source serving them"}[tier]
    nxt = TIERS[rank + 1] if rank + 1 < len(TIERS) else None
    needs = {T0: "an irradiance column (plane-of-array or GHI, W/m²)", T1: "a module temperature, ambient "
             "temperature or wind speed column", T2: "coordinates (read from the file or confirmed) and a forecast "
             "source that serves them", T3: ""}[tier]
    return TierRecord(tier, LABEL[tier], measured_fields(columns), why, nxt, needs, caps, t3)
