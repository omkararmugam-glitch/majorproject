"""Site-keyed model registry.

Layout::

    artifacts/models/<site_id>/site.json          site metadata (coordinates, tilt, azimuth,
                                                   capacity, UTC offset, module, training volume)
    artifacts/models/<site_id>/<model>.joblib     trained model
    artifacts/models/<site_id>/<model>.json       sidecar (features, training ranges for OOD,
                                                   per-regime validation errors, site block)

The 2010 dataset's site (``CFG.DEFAULT_SITE_ID``) is the first entry. Models saved before the
registry existed lived flat in ``artifacts/models/``; ``models.load_model`` still finds them
there, and :func:`migrate_legacy` moves them into the default site's directory.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from src.config import CFG
from src.utils.io import load_json, save_json
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

SITE_FILE = "site.json"
RESULTS_ROOT = CFG.MODELS_DIR.parent / "results"


def _sid(site_id: Optional[str]) -> str:
    return site_id or CFG.DEFAULT_SITE_ID


def site_dir(site_id: Optional[str] = None) -> Path:
    return CFG.MODELS_DIR / _sid(site_id)


def results_dir(site_id: Optional[str] = None) -> Path:
    """Results JSON location: flat for the default site (the tracked reports read it), nested otherwise."""
    sid = _sid(site_id)
    return RESULTS_ROOT if sid == CFG.DEFAULT_SITE_ID else RESULTS_ROOT / "sites" / sid


def default_site_metadata() -> dict:
    """The 2010 site, as inferred from the data (see site_inference.md); capacity is assumed."""
    return {"site_id": CFG.DEFAULT_SITE_ID, "name": "2010 HIT module (inferred site)",
            "latitude": CFG.SITE_LATITUDE_DEG, "longitude": CFG.SITE_LONGITUDE_DEG,
            "tilt": CFG.ARRAY_TILT_DEG, "azimuth": CFG.ARRAY_AZIMUTH_DEG,
            "utc_offset_hours": CFG.SITE_UTC_OFFSET_HOURS, "module": "S20_REV205",
            "rated_capacity_w": CFG.RATED_CAPACITY_W, "rated_capacity_assumed": True,
            "coordinates_inferred": True,
            "notes": "Coordinates, tilt and clock inferred from the data; capacity 205 W assumed from the "
                     "module designation S20_REV205."}


REQUIRED_SITE_FIELDS = ("latitude", "longitude", "tilt", "azimuth", "rated_capacity_w")


def register_site(site_id: str, metadata: dict) -> Path:
    """Write ``site.json`` for ``site_id`` (creating the directory). Returns its path."""
    missing = [k for k in REQUIRED_SITE_FIELDS if metadata.get(k) is None]
    if missing:
        raise ValueError(f"site metadata for {site_id!r} is missing {missing}")
    meta = {"utc_offset_hours": CFG.SITE_UTC_OFFSET_HOURS, **metadata, "site_id": site_id}
    path = save_json(meta, site_dir(site_id) / SITE_FILE)
    log.info("Registered site %s at %s", site_id, path.parent)
    return path


def site_metadata(site_id: Optional[str] = None) -> dict:
    sid = _sid(site_id)
    p = site_dir(sid) / SITE_FILE
    if p.exists():
        return load_json(p)
    if sid == CFG.DEFAULT_SITE_ID:
        return default_site_metadata()
    raise KeyError(f"site {sid!r} is not registered")


def list_sites() -> list[str]:
    """Registered site ids (default site first)."""
    found = sorted(p.parent.name for p in CFG.MODELS_DIR.glob(f"*/{SITE_FILE}"))
    out = [CFG.DEFAULT_SITE_ID] + [s for s in found if s != CFG.DEFAULT_SITE_ID]
    return out


def has_model(name: str, site_id: Optional[str] = None) -> bool:
    if (site_dir(site_id) / f"{name}.joblib").exists():
        return True
    return _sid(site_id) == CFG.DEFAULT_SITE_ID and (CFG.MODELS_DIR / f"{name}.joblib").exists()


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
        if not has_model(model, sid):
            continue
        d = _haversine_km(m["latitude"], m["longitude"], latitude, longitude)
        if d <= CFG.SITE_MATCH_KM and abs(m["tilt"] - tilt) <= 5 and abs(m["azimuth"] - azimuth) <= 5:
            if best is None or d < best[0]:
                best = (d, sid)
    return None if best is None else best[1]


def migrate_legacy() -> list[str]:
    """Move flat ``artifacts/models/*.joblib|json`` into the default site's directory (idempotent).

    Also stamps each moved sidecar with the default site's metadata block.
    """
    dest = site_dir(CFG.DEFAULT_SITE_ID)
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for p in sorted(CFG.MODELS_DIR.glob("*.joblib")):
        side = p.with_suffix(".json")
        shutil.move(str(p), dest / p.name)
        if side.exists():
            meta = load_json(side)
            meta.setdefault("site_id", CFG.DEFAULT_SITE_ID)
            meta.setdefault("site", default_site_metadata())
            save_json(meta, dest / side.name)
            side.unlink()
        moved.append(p.stem)
    if not (dest / SITE_FILE).exists():
        register_site(CFG.DEFAULT_SITE_ID, default_site_metadata())
    if moved:
        log.info("Migrated %d legacy models into %s", len(moved), dest)
    return moved
