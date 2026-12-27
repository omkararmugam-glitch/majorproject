"""Site-keyed registry. Every site is one entry among however many exist; none is the default.

Layout::

    artifacts/sites/<site_id>/site.json                 site metadata (location if known, capacity if derived, ...)
    artifacts/sites/<site_id>/fitted_parameters.json    FITTED values of THIS site (src.fitted)
    artifacts/sites/<site_id>/decision_trace.json       the ingestion graph's trace (src.ingestion.graph)
    artifacts/sites/<site_id>/<model>.joblib|json       trained model and sidecar

Every function takes a ``site_id``; called without one it raises (``NoSite``): there is no site to fall back to.
    artifacts/sites/<site_id>/results/*.json           result summaries of THIS site's models (every site, the frozen
                                                        one included: moved there with SHA-256 proof,
                                                        artifacts/build/move_results_sha256.json)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.config import CFG
from src.utils.io import load_json, save_json
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

SITE_FILE = "site.json"


class NoSite(ValueError):
    """A registry call named no site. There is no default site."""


def _sid(site_id: Optional[str]) -> str:
    if not site_id:
        raise NoSite("no site_id given: there is no default site")
    if (not isinstance(site_id, str) or site_id.endswith((".", " ")) or
            any(c in site_id for c in ("/", chr(92), ":", chr(0)))):
        raise KeyError("Expected one site directory name")
    return site_id


def site_dir(site_id: Optional[str]) -> Path:
    return CFG.MODELS_DIR / _sid(site_id)


class NoGeometry(ValueError):
    """A site's solar geometry (latitude, longitude, tilt, azimuth, UTC offset) is not in its own record. Nothing is
    borrowed from another site."""


def site_geometry(site_id: Optional[str]) -> dict:
    """The solar-geometry keyword arguments of ``site_id`` (``src.solar.solar_features``), from ITS site.json only.

    Altitude: the site's ``altitude_m`` if recorded, else 0.0 m (sea level, pvlib's own reference; only weakly affects
    clear-sky irradiance). Raises ``NoGeometry`` when any of the other five is absent: there is no default site."""
    m = site_metadata(site_id)
    keys = {"lat": "latitude", "lon": "longitude", "tilt": "tilt", "azimuth": "azimuth",
            "utc_offset_hours": "utc_offset_hours"}
    missing = [v for v in keys.values() if m.get(v) is None]
    if missing:
        raise NoGeometry(f"site {site_id!r} has no {', '.join(missing)} in its own record: solar-geometry features "
                         "cannot be computed, and no other site's geometry is used")
    g = {k: float(m[v]) for k, v in keys.items()}
    g["altitude"] = float(m.get("altitude_m") or 0.0)
    return g


def site_geometry_or_none(site_id: Optional[str]) -> Optional[dict]:
    try:
        return site_geometry(site_id) if site_id else None
    except (NoGeometry, KeyError):
        return None


def results_dir(site_id: Optional[str]) -> Path:
    """Results JSON location: ``artifacts/sites/<site_id>/results/``, for every site."""
    return site_dir(site_id) / "results"


REQUIRED_SITE_FIELDS = ("name",)


def register_site(site_id: str, metadata: dict) -> Path:
    """Write ``site.json`` for ``site_id`` (creating the directory). Location and capacity may be absent (None):
    a site whose location could not be established is still a site; nothing is filled in from another one."""
    missing = [k for k in REQUIRED_SITE_FIELDS if metadata.get(k) is None]
    if missing:
        raise ValueError(f"site metadata for {site_id!r} is missing {missing}")
    meta = {**metadata, "site_id": _sid(site_id)}
    path = save_json(meta, site_dir(site_id) / SITE_FILE)
    log.info("Registered site %s at %s", site_id, path.parent)
    return path


def site_metadata(site_id: Optional[str]) -> dict:
    sid = _sid(site_id)
    p = site_dir(sid) / SITE_FILE
    if p.exists():
        return load_json(p)
    raise KeyError(f"site {sid!r} is not registered")


def list_sites() -> list[str]:
    """Registered site ids, alphabetical. No site is listed first by rule."""
    return sorted(p.parent.name for p in CFG.MODELS_DIR.glob(f"*/{SITE_FILE}"))


def has_model(name: str, site_id: Optional[str]) -> bool:
    return (site_dir(site_id) / f"{name}.joblib").exists()


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(a)))


def match_site(latitude: float, longitude: float, tilt: float, azimuth: float,
               model: str = "conditional_env_time") -> Optional[str]:
    """The registered site (with ``model`` trained) matching this location and geometry, else None.

    Match = within ``CFG.SITE_MATCH_KM`` and tilt/azimuth within 5°. Nearest wins.
    """
    best: tuple[float, str] | None = None
    for sid in list_sites():
        try:
            m = site_metadata(sid)
        except KeyError:
            continue
        if not has_model(model, sid) or m.get("latitude") is None or m.get("tilt") is None:
            continue
        d = _haversine_km(m["latitude"], m["longitude"], latitude, longitude)
        if d <= CFG.SITE_MATCH_KM and abs(m["tilt"] - tilt) <= 5 and abs(m["azimuth"] - azimuth) <= 5:
            if best is None or d < best[0]:
                best = (d, sid)
    return None if best is None else best[1]


def measured_record_span(site_id: Optional[str]) -> Optional[tuple]:
    """(first, last) local time of the site's OWN cleaned measured record, or None when it has none."""
    from src.site_data import has_record, load_site_clean
    if not site_id:
        return None
    try:
        meta = site_metadata(site_id)
    except KeyError:
        return None
    if not meta.get("measured_record") or not has_record(site_id):
        return None
    t = load_site_clean(site_id)[CFG.TIME_COL]
    return t.min(), t.max()


def replays_measured_record(site_id: Optional[str]) -> bool:
    """Tier 1: the site has its own measured record AND its own short-horizon forecasters to replay over it."""
    return measured_record_span(site_id) is not None and has_model(f"forecast_h{CFG.FORECAST_HORIZONS[0]}", site_id)


def carries_frozen_evaluation(site_id: str) -> bool:
    """True for the one site whose record the frozen evaluation ran on: it is never retrained in place."""
    return site_id == CFG.FROZEN_EVALUATION_SITE_ID


def record_version(site_id: str, *, what: str, version: str, why: str, before: Optional[dict] = None,
                   after: Optional[dict] = None) -> list:
    """Append to the site's version history (site.json ``version_history``): what changed, when, why, and the fitted
    parameters before and after. Entries are appended, never edited."""
    from datetime import datetime, timezone
    m = site_metadata(site_id)
    hist = list(m.get("version_history") or [])
    hist.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "what": what, "version": version,
                 "why": why, "before": before, "after": after})
    m["version_history"] = hist
    save_json(m, site_dir(site_id) / SITE_FILE)
    return hist
