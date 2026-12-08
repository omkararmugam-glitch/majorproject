"""Coordinates sent to an external weather service: shown first, with an off switch. Default: ASK.

Every request that would carry a site's latitude and longitude to a weather service passes ``check`` first (the two
HTTP choke points: ``src.weather.fetch_open_meteo`` and ``src.weather.client.get_json``; a cache hit sends nothing and
is not checked). The setting has three values:

  ask     (default) nothing is sent for a site until a person has seen the notice (what is sent, to whom, why) and
          allowed it FOR THAT SITE; until then the request is not made and the caller gets ``CoordinatesNeedConsent``
          (a ``WeatherUnavailable``, so every path already reports it as "weather unavailable", with this reason)
  always  sent without asking (the person switched asking off)
  never   never sent: every weather-dependent output says why it is missing

Where the setting lives: ``data/privacy.json`` (untracked, this machine only), written by the Data page. A process
that runs without a person (a script, the test suite, the conformance suite) can set ``SOLAR_COORDINATE_SHARING`` to
ask / always / never; the environment wins over the file, and its use is recorded in whatever the script writes.
Nothing here is ever sent anywhere: the file holds the setting and the per-site consents with who gave them and when.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from src.config import PROJECT_ROOT
from src.weather import WeatherUnavailable

MODES = ("ask", "always", "never")
DEFAULT_MODE = "ask"
ENV = "SOLAR_COORDINATE_SHARING"
FILE = PROJECT_ROOT / "data" / "privacy.json"
OPERATORS = {"open-meteo.com": "Open-Meteo (open-meteo.com), a public weather API"}
DIGITS = 4                         # consent is per site: coordinates compared at 4 decimals (~11 m)


class CoordinatesNotSent(WeatherUnavailable):
    """A request was not made because of the coordinate-sharing setting; ``.notice`` says what would have been sent."""
    notice: Optional[dict] = None


class CoordinatesNeedConsent(CoordinatesNotSent):
    """Mode ask: no person has allowed sending these coordinates to this service yet."""


class CoordinatesSharingOff(CoordinatesNotSent):
    """Mode never: sending coordinates is switched off."""


def _load(path: Path = None) -> dict:
    p = path or FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(d: dict, path: Path = None) -> None:
    p = path or FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")


def mode() -> str:
    """ask | always | never: the environment (``SOLAR_COORDINATE_SHARING``), else ``data/privacy.json``, else ask."""
    env = (os.environ.get(ENV) or "").strip().lower()
    if env in MODES:
        return env
    m = str(_load().get("mode", DEFAULT_MODE)).lower()
    return m if m in MODES else DEFAULT_MODE


def mode_source() -> str:
    env = (os.environ.get(ENV) or "").strip().lower()
    if env in MODES:
        return f"environment variable {ENV}"
    return "the setting on the Data page (data/privacy.json)" if "mode" in _load() else "the default"


def set_mode(m: str, who: str = "user") -> None:
    if m not in MODES:
        raise ValueError(f"coordinate sharing must be one of {MODES}")
    d = _load()
    d["mode"] = m
    d.setdefault("history", []).append({"mode": m, "by": who, "at": _now()})
    _save(d)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _key(host: str, lat: float, lon: float) -> tuple:
    return (host, round(float(lat), DIGITS), round(float(lon), DIGITS))


def host_of(url: str) -> str:
    h = urlparse(url).netloc.lower()
    return next((k for k in OPERATORS if h == k or h.endswith("." + k)), h)


def granted(host: str, lat: float, lon: float) -> bool:
    k = _key(host, lat, lon)
    return any(_key(g["host"], g["latitude"], g["longitude"]) == k for g in _load().get("granted", []))


def grant(host: str, lat: float, lon: float, who: str = "user (Data page)") -> None:
    """A person allowed sending THESE coordinates to THIS service (recorded with who and when)."""
    if granted(host, lat, lon):
        return
    d = _load()
    d.setdefault("granted", []).append({"host": host, "latitude": round(float(lat), DIGITS),
                                        "longitude": round(float(lon), DIGITS), "by": who, "at": _now()})
    _save(d)


def revoke_all(who: str = "user") -> None:
    d = _load()
    d["granted"] = []
    d.setdefault("history", []).append({"revoked_all": True, "by": who, "at": _now()})
    _save(d)


def notice(url: str, params: dict, purpose: str = "") -> dict:
    """What would be sent, to whom, and why: shown BEFORE anything is sent."""
    host = host_of(url)
    lat, lon = params.get("latitude"), params.get("longitude")
    other = sorted(k for k in params if k not in ("latitude", "longitude"))
    return {"service": OPERATORS.get(host, host), "host": host, "url": url.split("?")[0],
            "latitude": lat, "longitude": lon,
            "sent": (f"the site's latitude {lat} and longitude {lon}, and the request parameters "
                     f"({', '.join(other)})" if other else f"the site's latitude {lat} and longitude {lon}"),
            "not_sent": "no measured data, no file, no site name, no account or personal details",
            "purpose": purpose or "weather for the site (irradiance, temperature, wind) for its forecast or estimate",
            "mode": mode(), "mode_source": mode_source()}


def check(url: str, params: dict, purpose: str = "") -> None:
    """Raise before a request that would send coordinates, unless the setting allows it for this site.

    ``CoordinatesNeedConsent`` (mode ask, no consent for these coordinates) and ``CoordinatesSharingOff`` (mode
    never) are both ``WeatherUnavailable``; each carries ``.notice`` (see ``notice``)."""
    if "latitude" not in params or "longitude" not in params:
        return
    m = mode()
    if m == "always":
        return
    info = notice(url, params, purpose)
    if m == "never":
        e = CoordinatesSharingOff(f"not sent: sending site coordinates to {info['service']} is switched off "
                                          f"({info['mode_source']}). Switch it on on the Data page to get weather")
        e.notice = info
        raise e
    if granted(info["host"], params["latitude"], params["longitude"]):
        return
    e = CoordinatesNeedConsent(f"not sent yet: {info['sent']} would go to {info['service']}. A person must "
                                       "allow it for this site first (Data page), or switch asking off")
    e.notice = info
    raise e


def needs_consent(exc: BaseException) -> Optional[dict]:
    """The notice of an exception raised by ``check``, else None (for the pages)."""
    return getattr(exc, "notice", None) if isinstance(exc, CoordinatesNotSent) else None
