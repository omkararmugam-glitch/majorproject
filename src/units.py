"""Unit detection and conversion to canonical units (W, W/m², °C, m/s).

A silent 1000x error is the worst failure mode of a generic pipeline: nothing raises, the model
trains happily, every prediction is wrong by three orders of magnitude. So:

* detection uses the column name's unit hint first (``power_kW``, ``Tamb_F``, ``wind_kmh``), then
  the value range, and reports the evidence (observed min / max / mean) behind the decision;
* every conversion is a record with ``confirmed=False`` until a person accepts it
  (``ColumnMapping.confirm_conversions``); ``schema.to_canonical`` refuses unconfirmed ones;
* a range that fits no known unit is REJECTED (e.g. irradiance max above 2000), never guessed.

Value-range rules (from the specification): irradiance 0–1500 W/m² (max <= 1.5 suggests kW/m²,
above 2000 suggests wrong units); temperatures −40–100 °C (250–350 suggests kelvin); wind
0–50 m/s (max above 100 suggests km/h); power non-negative (max below 10 suggests kW).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.schema import (AMBIENT_TEMP, CANONICAL_UNITS, IRRADIANCE, MODULE_TEMP, POWER, WIND_SPEED,
                        ColumnMapping, normalize_name)

# unit -> function(source values) -> canonical values
CONVERTERS = {
    POWER: {"W": None, "kW": lambda x: x * 1000.0, "MW": lambda x: x * 1.0e6},
    IRRADIANCE: {"W/m²": None, "kW/m²": lambda x: x * 1000.0},
    MODULE_TEMP: {"°C": None, "K": lambda x: x - 273.15, "°F": lambda x: (x - 32.0) * 5.0 / 9.0},
    AMBIENT_TEMP: {"°C": None, "K": lambda x: x - 273.15, "°F": lambda x: (x - 32.0) * 5.0 / 9.0},
    WIND_SPEED: {"m/s": None, "km/h": lambda x: x / 3.6, "mph": lambda x: x * 0.44704},
}
FORMULA = {"kW": "x 1000", "MW": "x 1e6", "kW/m²": "x 1000", "K": "- 273.15", "°F": "(x - 32) x 5/9",
           "km/h": "/ 3.6", "mph": "x 0.44704"}

# name hints (matched against the normalised name's suffix / tokens)
_HINTS = {
    POWER: [(r"mw$", "MW"), (r"kw$", "kW"), (r"(watts?|w)$", "W")],
    IRRADIANCE: [(r"kwm2$", "kW/m²"), (r"wm2$", "W/m²")],
    MODULE_TEMP: [(r"(degf|fahrenheit|f)$", "°F"), (r"(degk|kelvin|k)$", "K"), (r"(degc|celsius|c)$", "°C")],
    AMBIENT_TEMP: [(r"(degf|fahrenheit|f)$", "°F"), (r"(degk|kelvin|k)$", "K"), (r"(degc|celsius|c)$", "°C")],
    WIND_SPEED: [(r"(kmh|kph|kmph)$", "km/h"), (r"mph$", "mph"), (r"ms$", "m/s")],
}


ROBUST_Q = 0.005          # CONFIG: the unit is decided on the 0.5-99.5 % bulk of a column...
ROBUST_MIN_N = 100        # ...once it has this many values (below, on min / max)


@dataclass
class UnitDetection:
    unit: Optional[str]                 # None = implausible for this quantity in any known unit
    certain: bool                       # False = inferred from values alone; needs confirmation
    reason: str
    stats: dict = field(default_factory=dict)


def _stats(series: pd.Series) -> dict:
    v = pd.to_numeric(series, errors="coerce").to_numpy(float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}


def name_hint(canonical: str, name: str) -> Optional[str]:
    """Unit implied by the column name, if any (``Pmax_kW`` -> kW). Exact canonical-alias names give none."""
    from src.schema import ALIASES, base_name, bracket_unit
    n = normalize_name(base_name(name))
    bu = bracket_unit(name)
    if bu:                              # a units row's own statement ("[°F]") is read as a suffix of the name
        for pat, unit in _HINTS.get(canonical, []):
            if re.search(pat, normalize_name("x_" + bu)):
                return unit
    if n in {normalize_name(a) for a in ALIASES.get(canonical, ())}:
        return None                     # the bare alias itself (e.g. "ws", "tamb") carries no unit
    for pat, unit in _HINTS.get(canonical, []):
        if re.search(pat, n):
            return unit
    # a unit TOKEN inside the name ('module_temp_f_temp2', 'wind_speed_mph_windspeed', 'ac_power_1_kwac', 'w_avg'),
    # taken only when the name's quantity is this field and the unit is one this quantity can be in
    from src.schema import token_match
    canon, unit = token_match(name)
    if canon == canonical and unit in CONVERTERS.get(canonical, {}):
        return unit
    return None


def detect_unit(canonical: str, series: pd.Series, name: str = "") -> UnitDetection:
    """Detect the source unit of ``series`` for the canonical quantity, with evidence."""
    st = _stats(series)
    if st["n"] == 0:
        return UnitDetection(None, False, "no numeric values", st)
    # The unit is decided on the column's BULK (0.5 / 99.5 % quantiles once there are enough values), never on its
    # single most extreme value: one impossible reading is a row for the cleaner to quarantine, not a reason to leave
    # the whole column unmapped. min / max stay in the evidence.
    v = pd.to_numeric(series, errors="coerce")
    v = v[np.isfinite(v)]
    if len(v) >= ROBUST_MIN_N:
        lo, hi = float(v.quantile(ROBUST_Q)), float(v.quantile(1 - ROBUST_Q))
        # A MINORITY on a second scale (up to MIXED_SHARE of the column: a day in °F, a day of sign-flipped power) is
        # the repair ladder's to test (src.cleaning.repair), never a reason to re-read or reject the whole column. The
        # gates that a minority could trip (negative values, the °C ceiling) are read on that wider bulk.
        from src.config import CFG
        glo, ghi = float(v.quantile(CFG.MIXED_SHARE)), float(v.quantile(1 - CFG.MIXED_SHARE))
    else:
        lo, hi = st["min"], st["max"]
        glo, ghi = lo, hi
    hint = name_hint(canonical, name)
    rng = f"observed min {st['min']:.4g}, max {st['max']:.4g}, mean {st['mean']:.4g}" + (
        f"; bulk {lo:.4g} to {hi:.4g}" if (lo, hi) != (st["min"], st["max"]) else "")

    if canonical == POWER:
        if glo < -0.05 * max(abs(ghi), 1e-9):
            return UnitDetection(None, False, f"power has substantial negative values ({rng})", st)
        if hint:
            return UnitDetection(hint, True, f"column name indicates {hint} ({rng})", st)
        if hi < 10:
            return UnitDetection("kW", False, f"max below 10 suggests kW, not W ({rng}); could also be MW", st)
        return UnitDetection("W", True, f"values consistent with watts ({rng})", st)

    if canonical == IRRADIANCE:
        if glo < -50:
            return UnitDetection(None, False, f"irradiance far below zero ({rng})", st)
        if hint:
            return UnitDetection(hint, True, f"column name indicates {hint} ({rng})", st)
        if hi <= 1.5:
            return UnitDetection("kW/m²", False, f"max at most 1.5 suggests kW/m², not W/m² ({rng})", st)
        if hi <= 2000:
            note = "" if hi <= 1500 else "; above 1500 only cloud-edge enhancement can explain it"
            return UnitDetection("W/m²", True, f"values consistent with W/m² ({rng}{note})", st)
        return UnitDetection(None, False, f"max above 2000 suggests wrong units or a different quantity "
                                          f"(e.g. energy, J/cm²) ({rng})", st)

    if canonical in (MODULE_TEMP, AMBIENT_TEMP):
        # physical ceiling in °C: a module can reach ~90-100 °C, the air never exceeds ~60 °C
        ceiling_c = 100.0 if canonical == MODULE_TEMP else 60.0
        if hint == "K" or (hint is None and lo >= 200 and hi <= 350):
            if 200 <= lo and hi <= 400:
                return UnitDetection("K", hint == "K", f"values in 250–350 indicate kelvin ({rng})", st)
            return UnitDetection(None, False, f"named as kelvin but values are not ({rng})", st)
        if hint == "°F":
            return UnitDetection("°F", True, f"column name indicates °F ({rng})", st)
        if glo >= -40 and ghi <= (100.0 if hint == "°C" else ceiling_c):
            why = "column name indicates °C" if hint == "°C" else "values consistent with °C"
            return UnitDetection("°C", True, f"{why} ({rng})", st)
        if hint is None and glo >= -40 and ceiling_c < ghi <= 220:
            return UnitDetection("°F", False, f"max {ghi:.4g} is implausible in °C for {canonical.replace('_', ' ')} "
                                              f"(ceiling {ceiling_c:g} °C) but plausible in °F ({rng})", st)
        return UnitDetection(None, False, f"outside −40–100 °C and not kelvin/°F-like ({rng})", st)

    if canonical == WIND_SPEED:
        if glo < 0:
            return UnitDetection(None, False, f"negative wind speed ({rng})", st)
        if hint:
            return UnitDetection(hint, True, f"column name indicates {hint} ({rng})", st)
        if hi <= 50:
            return UnitDetection("m/s", True, f"values consistent with m/s ({rng})", st)
        if hi <= 200:
            return UnitDetection("km/h", False, f"max {hi:.4g} is implausible in m/s; suggests km/h ({rng})", st)
        return UnitDetection(None, False, f"wind max above 200 fits no known unit ({rng})", st)

    return UnitDetection(CANONICAL_UNITS.get(canonical), True, "no unit rule", st)


def conversion_record(canonical: str, column: str, unit: Optional[str], stats: dict, certain: bool,
                      reason: str) -> Optional[dict]:
    """A pending conversion record, or None when the unit is already canonical."""
    target = CANONICAL_UNITS.get(canonical)
    if unit is None or unit == target or canonical not in CONVERTERS:
        return None
    return {"canonical": canonical, "column": column, "from_unit": unit, "to_unit": target,
            "formula": FORMULA.get(unit, ""), "evidence": stats, "reason": reason,
            "inferred_from_values_only": not certain, "confirmed": False}


def apply_conversions(df: pd.DataFrame, mapping: ColumnMapping) -> tuple[pd.DataFrame, list[dict]]:
    """Convert canonical columns to canonical units according to ``mapping.units``.

    Columns already in canonical units are not touched (not even copied), so a dataset that needs
    no conversion passes through bit-identical.
    """
    log: list[dict] = []
    out = df
    for canon, unit in mapping.units.items():
        fn = CONVERTERS.get(canon, {}).get(unit)
        if fn is None or canon not in df.columns:
            continue
        if out is df:
            out = df.copy()
        before = _stats(out[canon])
        out[canon] = fn(pd.to_numeric(out[canon], errors="coerce").astype(float))
        after = _stats(out[canon])
        log.append({"canonical": canon, "from_unit": unit, "to_unit": CANONICAL_UNITS[canon],
                    "formula": FORMULA.get(unit, ""), "before": before, "after": after})
    return out, log
