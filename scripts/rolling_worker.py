"""Explicitly started CPU worker. No network, no browser, no catch-up predictions."""

from __future__ import annotations

import json
import logging
import time
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from app.components import activity as db
from app.components.outlook_archive import claim, retry
from app.components.verification import extend_hourly_record, save_outlook
from src.registry import list_sites, site_metadata
from src.site_data import load_site_clean
from src.site_outlook import first_hour, profile
from src.site_state import has_geographic_coordinates
from src.tomorrow import site_zone


def clock() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def tick(site: str, every_hours: int = 1, attempts: int = 3) -> str:
    if type(every_hours) is not int or every_hours not in (1, 2, 3, 4, 6, 8, 12, 24):
        raise ValueError("Choose an interval dividing a day")
    if type(attempts) is not int or not 1 <= attempts <= 5 or site not in list_sites():
        raise ValueError("Invalid attempt count or unknown site")
    meta = site_metadata(site)
    if not has_geographic_coordinates(meta):
        raise ValueError("Missing verified coordinates")
    version = str(meta.get("current_version") or "unknown")
    now = clock()
    zone = site_zone(meta)[0]
    local = now.tz_convert(zone)
    slot = (
        f"{local.date()}-{local.hour // every_hours * every_hours:02d}"
        if every_hours > 1
        else db.utc_iso(first_hour(now, zone))
    )
    token = claim(site, slot, version, now, attempts)
    if not token:
        return "skipped"
    try:
        start = first_hour(now, zone)
        history = extend_hourly_record(site, load_site_clean(site), start, as_of=now)
        frame, last = profile(history, meta, start)
        if str(site_metadata(site).get("current_version") or "unknown") != version:
            raise ValueError("Model changed during computation")
        frame.attrs["origin"] = "offline worker"
        frame.attrs["schedule"] = {
            "every_hours": every_hours,
            "attempt_limit": attempts,
            "slot": slot,
            "zone": str(zone),
            "inputs_as_of_utc": db.utc_iso(now),
            "last_reading_utc": db.utc_iso(last) if last is not None else None,
        }
        save_outlook(site, frame, version, issued=clock(), job=(slot, token))
    except Exception as exc:
        retry(site, slot, version, token, clock(), exc)
        raise
    return "done"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    jobs = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not isinstance(jobs, list) or not jobs:
        parser.error("Expected nonempty list of site configurations")
    logging.basicConfig(level=logging.INFO)
    while True:
        failed = False
        for job in jobs:
            try:
                state = tick(**job)
                if state != "skipped" or args.once:
                    logging.info("rolling job %s %s", job["site"], state)
            except Exception as exc:
                failed = True
                logging.error("Rolling job failed (%s)", type(exc).__name__)
        if args.once:
            return int(failed)
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
