"""One formatter per quantity, so the same quantity has the same decimals and unit everywhere.

Every function returns a string and never 'None', 'nan' or 'inf': a missing value is ``MISSING``. Where a value
must not be shown at all (a hard out-of-domain prediction), the caller does not call these.
"""
from __future__ import annotations

import math
from datetime import datetime

MISSING = "—"
DP = {"power": 1, "mae": 2, "irradiance": 0, "temp": 1, "wind": 1, "energy": 1, "yield": 0, "score": 2,
      "prob": 3, "pct": 1, "seconds": 2, "ratio": 3}


def ok(x) -> bool:
    try:
        return x is not None and not isinstance(x, bool) and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def num(x, kind: str, unit: str = "") -> str:
    if not ok(x):
        return MISSING
    s = f"{float(x):,.{DP[kind]}f}"
    return f"{s} {unit}".strip()


def power(x) -> str: return num(x, "power", "W")
def mae(x) -> str: return num(x, "mae", "W")
def irradiance(x) -> str: return num(x, "irradiance", "W/m²")
def temp(x) -> str: return num(x, "temp", "°C")
def wind(x) -> str: return num(x, "wind", "m/s")
def energy(x) -> str: return num(x, "energy", "kWh")
def specific_yield(x) -> str: return num(x, "yield", "kWh/kWp")
def score(x) -> str: return num(x, "score")
def prob(x) -> str: return num(x, "prob")
def seconds(x) -> str: return num(x, "seconds", "s")
def count(x) -> str: return f"{int(x):,}" if ok(x) else MISSING


def pct(x) -> str:
    return MISSING if not ok(x) else f"{100 * float(x):.{DP['pct']}f} %"


def interval(lo, hi) -> str:
    return f"{num(lo, 'power')} – {num(hi, 'power')} W" if ok(lo) and ok(hi) else MISSING


def stamp(t) -> str:
    """A timestamp as people read it, to the minute."""
    if t is None:
        return MISSING
    if isinstance(t, (int, float)):
        t = datetime.fromtimestamp(t)
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace("Z", "+00:00"))
    return t.strftime("%Y-%m-%d %H:%M")


# column formats for st.dataframe NumberColumn, by quantity (right-aligned by Streamlit)
def col_format(kind: str) -> str:
    return f"%.{DP[kind]}f"
