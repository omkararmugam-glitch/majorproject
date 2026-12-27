"""Asking for a target: one resolver for the prediction control and the agent's prediction tool.

``resolve_target(request, site)`` turns "next hour", "today", "tomorrow", "2026-11-28", "2026-11-28 14:00" or a
dict ``{relative | date, hour, granularity}`` into a concrete window. Relative dates resolve in the SITE's timezone
(the IANA timezone stored with the site, or its fixed clock), never the server's. The resolution is echoed back
("tomorrow -> 2026-11-28, 00:00-23:59 IST").

Refusals (``TargetRefused``), each naming its cause:
    beyond_horizon   the target lies past what the forecast source serves (its furthest date is named)
    granularity      not permitted for this site state and weather tier (sub-hourly: irradiance decorrelation;
                     weekly / monthly: no residual history of the site's own)
    A8               raised later, by the cleaning layer, when the target window does not survive cleaning

The source horizon is QUERIED (``source_horizon``) and recorded, never assumed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Union

import pandas as pd

from src.config import CFG, PROJECT_ROOT

GRANULARITIES = ("sub_hourly", "hour", "day", "week", "month")
RELATIVE = {"next hour": "hour", "next_hour": "hour", "today": "day", "tomorrow": "day"}
HORIZON_FILE = PROJECT_ROOT / "artifacts" / "live_sites" / "source_horizon.json"
RECORD_START, RECORD_END = pd.Timestamp("2010-01-01"), pd.Timestamp("2010-12-31 23:59")


class TargetRefused(ValueError):
    def __init__(self, kind: str, reason: str, **detail):
        super().__init__(reason)
        self.kind, self.reason, self.detail = kind, reason, detail

    def to_dict(self) -> dict:
        return {"kind": self.kind, "reason": self.reason, **self.detail}


@dataclass
class Target:
    request: str
    start_utc: str
    end_utc: str                    # exclusive
    granularity: str
    tier: str                       # "1" measured record (replay) | "3" forecast weather
    timezone: str
    echo: str

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- the site's clock
def site_tz(meta: dict):
    """The site's timezone: its IANA zone if stored, else its fixed clock offset."""
    if meta.get("timezone"):
        from zoneinfo import ZoneInfo
        return ZoneInfo(meta["timezone"])
    if meta.get("utc_offset_hours") is None:
        raise ValueError(f"site {meta.get('site_id')!r} has no timezone or UTC offset in its own record: a target "
                         "time cannot be placed on its clock, and no other site's clock is used")
    off = float(meta["utc_offset_hours"])
    return timezone(timedelta(hours=off), "IST" if off == 5.5 else f"UTC{off:+g}")


def _tz_label(tz, t: datetime) -> str:
    name = t.astimezone(tz).tzname() or ""
    return name if name and not name.startswith("UTC") else (name or "UTC")


# --------------------------------------------------------------------------- the granularity matrix
def permitted_granularities(state: str, tier: str) -> dict:
    """{granularity: None if permitted, else the reason it is not} (the section 8A matrix)."""
    from src.site_state import decorrelation
    deco = ("sub-hourly is refused outside Tier 1 (measured on site): irradiance decorrelates, rho = (1 + d/(tau v))^-1 "
            f"gives {decorrelation(2500, 600):.2f} at half a 5 km pixel for a 10-min average, and no grid or pixel "
            "resolution recovers it")
    own = "weekly and monthly totals need this site's own residual history to calibrate, which it does not have"
    out = {g: None for g in GRANULARITIES}
    if not (state == "VALIDATED" and str(tier) == "1"):
        out["sub_hourly"] = deco
    if state == "UNVALIDATED":
        out["week"] = out["month"] = own
    if state == "ACCUMULATING":
        out["week"] = out["month"] = None    # from its own record only (resolved against that record)
    return out                            # VALIDATED on Tier 2/3: weekly/monthly totals allowed, with no interval


# --------------------------------------------------------------------------- the source horizon
def source_horizon(site_meta: dict, refresh: bool = False, today: Optional[datetime] = None) -> dict:
    """Query the Forecast API once per UTC day for the window it actually serves (forecast_days 16, past_days 92) at
    this site, and record it. Returns {"first_date", "last_date", "model", "queried_at", ...}."""
    from src.weather import client as W
    day = (today or datetime.now(timezone.utc)).date()
    cache = {}
    if HORIZON_FILE.exists():
        try:
            stored = json.loads(HORIZON_FILE.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                cache = stored
        except (ValueError, FileNotFoundError):
            pass
    key = f"{site_meta['latitude']:.2f},{site_meta['longitude']:.2f}:{day.isoformat()}"
    if key in cache and not refresh:
        return cache[key]
    params = {"latitude": round(site_meta["latitude"], 4), "longitude": round(site_meta["longitude"], 4),
              "timezone": "GMT", "hourly": "shortwave_radiation_instant", "forecast_days": 16, "past_days": 92}
    path = W.CACHE_DIR / "horizon" / f"{key.replace(':', '_').replace(',', '_')}.json"
    payload = W.get_json(W.ENDPOINTS["forecast"], params, None if refresh else path)
    h = payload.get("hourly") or {}
    t = [ti for ti, v in zip(h.get("time", []), h.get("shortwave_radiation_instant", [])) if v is not None]
    if not t:
        raise W.WeatherUnavailable("No irradiance data available for this site's forecast range.")
    rec = {"first_date": t[0][:10], "last_date": t[-1][:10], "last_hour_utc": t[-1], "model": "best_match (default)",
           "requested": {"forecast_days": 16, "past_days": 92}, "queried_at": datetime.now(timezone.utc).isoformat(
               timespec="seconds"), "hours_served": len(t), "hours_returned": len(h["time"])}
    cache[key] = rec
    HORIZON_FILE.parent.mkdir(parents=True, exist_ok=True)
    HORIZON_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return rec


# --------------------------------------------------------------------------- the resolver
def _parse(request) -> dict:
    if isinstance(request, dict):
        return dict(request)
    s = str(request).strip().lower()
    for rel in RELATIVE:
        if s.startswith(rel):
            rest = s[len(rel):].strip()
            out = {"relative": rel.replace("_", " ")}
            if rest:
                try:
                    out["hour"] = pd.Timestamp(f"2000-01-01 {rest}").hour
                except ValueError:
                    pass
            return out
    ts = pd.Timestamp(request)
    has_time = any(ch in str(request) for ch in (":", "T", " ")) and not (ts.hour == 0 and ts.minute == 0
                                                                          and ":" not in str(request))
    return {"date": ts.strftime("%Y-%m-%d"), **({"hour": ts.hour, "minute": ts.minute} if has_time else {})}


def resolve_target(request: Union[str, dict], site: Union[str, dict], *, now: Optional[datetime] = None,
                   granularity: Optional[str] = None, check_horizon: bool = True) -> Target:
    """A request -> a concrete window in UTC, resolved in the site's timezone, checked against the granularity matrix
    and the source horizon. ``now`` is injectable (a UTC container clock in tests)."""
    from src.registry import site_metadata
    from src.site_state import site_state
    meta = site if isinstance(site, dict) else site_metadata(site)
    sid = meta.get("site_id")
    from src.registry import measured_record_span
    span = measured_record_span(sid)                  # tier 1 only inside THIS site's own measured record
    tz = site_tz(meta)
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    local_now = now.tz_convert(tz)
    r = _parse(request)
    g = granularity or r.get("granularity")
    if "relative" in r:
        base = local_now.normalize()
        if r["relative"] == "next hour":
            start = local_now.floor("h") + pd.Timedelta(hours=1)
            g = g or "hour"
        else:
            start = base + pd.Timedelta(days=1 if r["relative"] == "tomorrow" else 0)
            if "hour" in r:
                start, g = start + pd.Timedelta(hours=r["hour"]), g or "hour"
            g = g or "day"
    else:
        start = pd.Timestamp(r["date"]).tz_localize(tz)
        if "hour" in r:
            start = start + pd.Timedelta(hours=r["hour"], minutes=r.get("minute", 0))
            g = g or ("sub_hourly" if r.get("minute") else "hour")
        g = g or "day"
    if g == "instant":                    # a what-if timestamp: the exact time, no window, no matrix (inputs supplied)
        naive = start.tz_convert(tz).tz_localize(None)
        tier = "1" if (span and span[0] <= naive <= span[1] + pd.Timedelta(days=1)) else "3"
        label = _tz_label(tz, start.to_pydatetime())
        return Target(str(request), str(start.tz_convert("UTC")), str(start.tz_convert("UTC")), "instant", tier,
                      str(label), f"{r.get('relative') or request} → {start:%Y-%m-%d %H:%M} {label} (instant)")
    if g not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}")
    if g == "day":
        start = start.normalize()
        end = start + pd.Timedelta(days=1)
    elif g == "week":
        start = start.normalize() - pd.Timedelta(days=start.weekday())
        end = start + pd.Timedelta(days=7)
    elif g == "month":
        start = start.normalize().replace(day=1)
        end = start + pd.offsets.MonthBegin(1)
    elif g == "hour":
        start = start.floor("h")
        end = start + pd.Timedelta(hours=1)
    else:
        end = start + pd.Timedelta(minutes=10)
    # tier: the site's own measured record (replay) inside its span, forecast weather otherwise
    naive = start.tz_convert(tz).tz_localize(None)
    tier = "1" if (span and span[0].normalize() <= naive <= span[1]) else "3"
    state = site_state(sid)
    why = permitted_granularities(state, tier)[g]
    label = _tz_label(tz, start.to_pydatetime())
    shown = f"{r.get('relative') or request}"
    span = (f"{start:%Y-%m-%d}, 00:00–23:59 {label}" if g == "day" else
            f"{start:%Y-%m-%d} to {(end - pd.Timedelta(minutes=1)):%Y-%m-%d} {label}" if g in ("week", "month") else
            f"{start:%Y-%m-%d %H:%M}–{end:%H:%M} {label}")
    echo = f"{shown} → {span} ({g}, tier {tier})"
    if why:
        raise TargetRefused("granularity", f"{g} is not available for this site ({state}, tier {tier}): {why}",
                            echo=echo, granularity=g, state=state, tier=tier)
    if tier == "3" and check_horizon:
        hz = source_horizon(meta, today=now.to_pydatetime())
        last = pd.Timestamp(hz["last_hour_utc"]).tz_localize("UTC")
        first = pd.Timestamp(hz["first_date"]).tz_localize("UTC")
        if end.tz_convert("UTC") - pd.Timedelta(minutes=1) > last:
            raise TargetRefused("beyond_horizon", f"the target ends after the furthest time the forecast source serves "
                                f"for this site ({hz['last_hour_utc'][:16]} UTC, i.e. {hz['last_date']}); it is refused, "
                                "not extrapolated", echo=echo, furthest_date=hz["last_date"], horizon=hz)
        if start.tz_convert("UTC") < first:
            raise TargetRefused("beyond_horizon", f"the target starts before the earliest date the forecast source "
                                f"serves ({hz['first_date']}, past_days 92)", echo=echo, earliest_date=hz["first_date"])
    return Target(str(request), str(start.tz_convert("UTC")), str(end.tz_convert("UTC")), g, tier, str(label), echo)
