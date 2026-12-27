"""PHYSICS: the numbers that are true for any PV array anywhere. Nothing in this module was fitted to a dataset.

Every number in the system is one of three kinds:

* PHYSICS (this module): true for any array, any site, any season. Each constant carries its justification.
* FITTED (``src/fitted.py``): derived from ONE dataset and stored in ``artifacts/sites/<site_id>/fitted_parameters.json``.
  A fitted value is never used on another dataset: not as a default, a fallback or a prior.
* CONFIG (``src/config.py``): a deliberate choice, stated once, the same everywhere (alpha, a MAD multiplier, a minimum
  history).

The irradiance limits are functions of the timestamp (extraterrestrial irradiance ``Sa`` and solar zenith), so they
adapt to any latitude and season with no tuning. They are the BSRN recommended QC tests:

    C. N. Long and E. G. Dutton, "BSRN Global Network recommended QC tests, V2.0", Baseline Surface Radiation
    Network. https://bsrn.awi.de/fileadmin/user_upload/bsrn.awi.de/Publications/BSRN_recommended_QC_tests_V2.pdf
    Page 1: physically possible limits. Page 2: extremely rare limits. Page 3: comparison (consistency) tests.

The implementation is ``pvanalytics.quality.irradiance`` (pvlib organisation; code from the Solar Forecast Arbiter),
whose tables are asserted equal to the primary source in ``tests/test_physics_standards.py``.

DNI extremely-rare exponent, verified against the primary source (page 2), 2026-11-27: the direct NORMAL limit is
``Sa x 0.95 x mu0^0.2 + 10``. The same page gives the direct HORIZONTAL form ``Sa x 0.95 x mu0^1.2 + 10``. Direct
normal = direct horizontal / mu0, and mu0^1.2 / mu0 = mu0^0.2, so the 0.2 is not a typo: it is the 1.2 of every
other term, divided by mu0 once.
"""
from __future__ import annotations

from functools import lru_cache
from types import MappingProxyType

from pvanalytics.quality.irradiance import QCRAD_CONSISTENCY, QCRAD_LIMITS_EXTREME, QCRAD_LIMITS_PHYSICAL

# --------------------------------------------------------------------------- irradiance (BSRN / QCRad)
# Long & Dutton p.1-2. pvanalytics' tables are the implementation; the transcription below is the primary source,
# kept so that a test can prove the library still says what the paper says.
BSRN_PHYSICAL = MappingProxyType({
    "ghi": {"mult": 1.5, "exp": 1.2, "min": 100, "lb": -4},     # p.1 "Global SWdn Max: Sa x 1.5 x mu0^1.2 + 100"
    "dhi": {"mult": 0.95, "exp": 1.2, "min": 50, "lb": -4},     # p.1 "Diffuse SW Max: Sa x 0.95 x mu0^1.2 + 50"
    "dni": {"mult": 1.0, "exp": 0.0, "min": 0, "lb": -4},       # p.1 "Direct Normal SW Max: Sa"
})
BSRN_EXTREME = MappingProxyType({
    "ghi": {"mult": 1.2, "exp": 1.2, "min": 50, "lb": -2},      # p.2 "Global SWdn Max: Sa x 1.2 x mu0^1.2 + 50"
    "dhi": {"mult": 0.75, "exp": 1.2, "min": 30, "lb": -2},     # p.2 "Diffuse SW Max: Sa x 0.75 x mu0^1.2 + 30"
    "dni": {"mult": 0.95, "exp": 0.2, "min": 10, "lb": -2},     # p.2 "Direct Normal SW Max: Sa x 0.95 x mu0^0.2 + 10"
})
QCRAD_PHYSICAL = QCRAD_LIMITS_PHYSICAL      # pvanalytics' copy, asserted equal to BSRN_PHYSICAL by test
QCRAD_EXTREME = QCRAD_LIMITS_EXTREME        # pvanalytics' copy, asserted equal to BSRN_EXTREME by test
QCRAD_COMPARISON = QCRAD_CONSISTENCY        # p.3: closure +/-8 % (SZA<75) / +/-15 % (75-93); diffuse ratio 1.05 / 1.10

# Radiometers read slightly negative at night (thermal offset, radiative cooling of the dome). Between the lower
# bound and 0 is a normal reading: it is clamped to 0 (the one permitted clip). Below it is bad data: quarantined.
IRRADIANCE_LB_PHYSICAL = -4.0               # W/m², Long & Dutton p.1, every SW component
IRRADIANCE_LB_EXTREME = -2.0                # W/m², Long & Dutton p.2
COMPARISON_MIN_W = 50.0                     # W/m², p.3 "For Sum SW < 50 Wm-2, test not possible"
COMPARISON_MAX_SZA = 93.0                   # degrees, p.3 upper zenith of the comparison tests

# Plane of array. BSRN gives no POA limit. Without optical concentration no surface receives more than the
# extraterrestrial normal flux Sa beyond the transient cloud-edge enhancement every radiometer sees; the allowance is
# the same additive term BSRN uses for the physically-possible global limit (p.1, "+ 100"). Applied to POA only: POA
# legitimately exceeds GHI at tilt, so the GHI limit would quarantine good POA data.
POA_ALLOWANCE_W = 100.0

# --------------------------------------------------------------------------- standard test conditions
# IEC 60904-3 / IEC 61215 STC: the definition of rated (nameplate) power. A definition, not a measurement.
G_STC_W_M2 = 1000.0
T_STC_C = 25.0

# --------------------------------------------------------------------------- performance ratio
# PR = (P / P0) / (G_poa / G_STC). Losses (temperature, soiling, mismatch, inverter, wiring) keep it below 1; cold
# modules and albedo can lift it slightly above. Above ~1.3 the array would be converting more than its nameplate
# efficiency allows at any temperature a module reaches; below ~0.05 with the sun up it is not producing at all
# (an outage or a disconnected string), not an "underperforming" reading. These bound what a ROW can be.
PR_MAX = 1.3
PR_MIN = 0.05
# Outage: power under PR_MIN of what the array makes at that irradiance, with the irradiance high enough that the
# expected output is unmistakable (at 200 W/m² an array delivers about a fifth of nameplate; under 5 % of that it is
# not producing). Reported under its own rule, not as a low power/irradiance ratio, so outages are counted apart.
OUTAGE_MIN_IRRADIANCE_W = 200.0
# Night power: with the sun more than 6° below the horizon (the end of civil twilight) no PV array receives light it
# can convert, so measured AC power above a small tolerance is a meter or timestamp fault, not generation. The
# tolerance (1 % of the reference power: nameplate, or without one the file's own 99th-percentile power) leaves the
# small readings an idle inverter really shows: standby draw is NEGATIVE, and a meter's zero offset is far below it.
NIGHT_SUN_ELEVATION_DEG = -6.0
NIGHT_POWER_TOLERANCE_FRACTION = 0.01
# A healthy array's MEDIAN PR sits well inside (0.5, 1.1) by construction (Dierauf et al., NREL/TP-5200-57991, 2013,
# report typical 0.7-0.9). A median outside it says the capacity used to compute PR is wrong, not that the rows are.
PR_MEDIAN_PLAUSIBLE = (0.5, 1.1)

# --------------------------------------------------------------------------- temperatures, wind
# Power temperature coefficient of commercial PV technologies: about -0.25 %/°C (heterojunction, CdTe) to
# -0.5 %/°C (multicrystalline Si). The physical band used to reject a contaminated fit is wider: -0.1 to -0.6 %/°C.
TEMP_COEFF_PLAUSIBLE = (-0.006, -0.001)     # 1/°C
# Encapsulant and cell limits: a module does not operate above ~100 °C (IEC 61215 qualifies to 85 °C; hot spots
# excepted). Below the coldest air ever recorded it cannot be either (radiative cooling is a few kelvin).
MODULE_TEMP_C = (-90.0, 100.0)
# Air temperature records: -89.2 °C (Vostok, 1983) and 56.7 °C (Death Valley, 1913; 54.4 °C reliably measured).
AIR_TEMP_C = (-90.0, 60.0)
# Strongest measured surface wind gust: 113.3 m/s (Barrow Island, 1996). Wind cannot be negative.
WIND_M_S = (0.0, 113.3)
KELVIN_OFFSET = 273.15

# Unit scales a temperature column could be on, as the band of plausible AIR temperatures on each: used only to tell
# two scales apart inside one column (a minority is converted only when the repair ladder's test against the data
# passes: src.cleaning.repair; otherwise its rows are quarantined).
TEMP_SCALE_BANDS = MappingProxyType({
    "°C": AIR_TEMP_C,
    "°F": (AIR_TEMP_C[0] * 9 / 5 + 32, AIR_TEMP_C[1] * 9 / 5 + 32),
    "K": (AIR_TEMP_C[0] + KELVIN_OFFSET, AIR_TEMP_C[1] + KELVIN_OFFSET),
})


def c_to_f(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def bounds() -> dict[str, tuple[float, float]]:
    """Physical bounds for the non-irradiance canonical columns. Irradiance has no fixed bound: see ``src.qc``."""
    return {"module_temp": MODULE_TEMP_C, "ambient_temp": AIR_TEMP_C, "wind_speed": WIND_M_S}


@lru_cache(maxsize=1)
def sa_max() -> float:
    """The largest extraterrestrial normal irradiance in any year (perihelion), W/m² (pvlib, Spencer)."""
    import pandas as pd
    import pvlib
    return float(pvlib.irradiance.get_extra_radiation(pd.date_range("2001-01-01", periods=366, freq="D")).max())


def irradiance_bounds(kind=None) -> tuple[float, float]:
    """Physically-possible irradiance with no time or place known: the envelope of the per-timestamp limits at
    mu0 = 1 and the year's largest Sa. POA: max Sa + POA_ALLOWANCE_W. GHI: BSRN p.1 at mu0 = 1. Unknown kind: the
    looser of the two (a stricter bound would reject good data). Lower bound: Long & Dutton's radiometer floor.
    Not a fixed ceiling: it is computed from Sa, and per-timestamp checks (src.qc) use Sa(t) and mu0(t)."""
    sa = sa_max()
    poa = sa + POA_ALLOWANCE_W
    g = BSRN_PHYSICAL["ghi"]
    ghi = sa * g["mult"] + g["min"]
    hi = poa if kind == "poa" else ghi if kind == "ghi" else max(poa, ghi)
    return IRRADIANCE_LB_PHYSICAL, hi
