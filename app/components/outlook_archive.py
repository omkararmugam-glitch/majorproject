"""Append-only snapshots and recoverable, single-host rolling forecast jobs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
import zlib

import pandas as pd

from app.components import activity as db

FEATURE_VERSION = "site-outlook-1"
SCHEMA = """
CREATE TABLE IF NOT EXISTS rolling_issues (
 site TEXT NOT NULL, slot TEXT NOT NULL, version TEXT NOT NULL, mode TEXT NOT NULL,
 issued TEXT NOT NULL, feature_version TEXT NOT NULL, sha256 TEXT NOT NULL,
 settings TEXT NOT NULL, payload BLOB NOT NULL,
 PRIMARY KEY(site,slot,version,mode,feature_version));
CREATE TRIGGER IF NOT EXISTS rolling_no_update BEFORE UPDATE ON rolling_issues
 BEGIN SELECT RAISE(ABORT,'immutable rolling issue'); END;
CREATE TRIGGER IF NOT EXISTS rolling_no_delete BEFORE DELETE ON rolling_issues
 BEGIN SELECT RAISE(ABORT,'immutable rolling issue'); END;
CREATE TABLE IF NOT EXISTS rolling_weather (
 sha256 TEXT PRIMARY KEY, compressed_json BLOB NOT NULL);
CREATE TRIGGER IF NOT EXISTS rolling_weather_no_change BEFORE UPDATE ON rolling_weather
 BEGIN SELECT RAISE(ABORT,'immutable weather'); END;
CREATE TRIGGER IF NOT EXISTS rolling_weather_no_remove BEFORE DELETE ON rolling_weather
 BEGIN SELECT RAISE(ABORT,'immutable weather'); END;
CREATE TABLE IF NOT EXISTS rolling_events (
 id INTEGER PRIMARY KEY, site TEXT NOT NULL, slot TEXT NOT NULL, version TEXT NOT NULL,
 attempt INTEGER NOT NULL, event TEXT NOT NULL, at_utc TEXT NOT NULL, error TEXT);
CREATE INDEX IF NOT EXISTS rolling_events_site ON rolling_events(site, at_utc);
CREATE INDEX IF NOT EXISTS rolling_events_order ON rolling_events(site, id);
CREATE TABLE IF NOT EXISTS rolling_jobs (
 site TEXT NOT NULL, slot TEXT NOT NULL, version TEXT NOT NULL,
 token TEXT NOT NULL, attempts INTEGER NOT NULL, state TEXT NOT NULL,
 next_try TEXT NOT NULL, error TEXT, PRIMARY KEY(site,slot,version));
"""


def initialize(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.execute("BEGIN IMMEDIATE")


def _issue_digest(site, slot, version, mode, issued, feature_version, payload_sha, settings):
    """Detect accidental corruption of issue identity and settings as well as predictions."""
    fields = [site, slot, version, mode, issued, feature_version, payload_sha, settings]
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def snapshot(
    con, site: str, version: str, now: pd.Timestamp, frame: pd.DataFrame
) -> bool:
    if frame.empty or not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("A nonempty timezone-aware forecast is required")
    if not frame.index.equals(
        pd.date_range(frame.index[0], periods=len(frame), freq="h")
    ):
        raise ValueError("Forecast hours must be contiguous")
    if frame.index[0] <= now:
        raise ValueError("Rebuild expired forecast before issuance")
    settings = dict(
        zone=str(frame.index.tz),
        interval="experimental scenarios",
        low_output_days=frame.attrs.get("low_output_days"),
        provider="Open-Meteo" if frame.weather.any() else None,
        capacity_kw=frame.attrs.get("capacity"),
        climate=frame.attrs.get("climate"),
        irradiance=frame.attrs.get("irradiance"),
        hours=len(frame),
        origin=frame.attrs.get("origin", "dashboard"),
    )
    if "schedule" in frame.attrs:
        settings["schedule"] = frame.attrs["schedule"]
    raw = (
        frame.tz_convert("UTC")
        .to_json(orient="split", date_format="iso", double_precision=15)
        .encode()
    )
    mode = "weather" if frame.weather.any() else "local"
    info = frame.attrs.get("weather_snapshot")
    if info and mode == "weather":
        response = info["response"].encode()
        digest = hashlib.sha256(response).hexdigest()
        settings["weather"] = {k: v for k, v in info.items() if k != "response"}
        settings["weather"]["sha256"] = digest
    slot = db.utc_iso(frame.index[0])
    issued = db.utc_iso(now)
    payload_sha = hashlib.sha256(raw).hexdigest()
    settings["issue_sha256"] = _issue_digest(
        site, slot, version, mode, issued, FEATURE_VERSION, payload_sha, settings
    )
    added = con.execute(
        """INSERT INTO rolling_issues VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
        (
            site,
            slot,
            version,
            mode,
            issued,
            FEATURE_VERSION,
            payload_sha,
            json.dumps(settings, allow_nan=False),
            zlib.compress(raw),
        ),
    )
    if added.rowcount and "weather" in settings:
        con.execute(
            "INSERT OR IGNORE INTO rolling_weather VALUES(?,?)",
            (digest, zlib.compress(response)),
        )
    return bool(added.rowcount)


def _record_event(con, site, slot, version, now):
    con.execute(
        """INSERT INTO rolling_events(site,slot,version,attempt,event,at_utc,error)
           SELECT site,slot,version,attempts,state,?,error FROM rolling_jobs
           WHERE site=? AND slot=? AND version=?""",
        (db.utc_iso(now), site, slot, version),
    )


def claim(
    site: str, slot: str, version: str, now: pd.Timestamp, attempts: int
) -> str | None:
    token = uuid.uuid4().hex
    lease = db.utc_iso(now + pd.Timedelta(minutes=10))
    with db.connection() as con:
        initialize(con)
        r = con.execute(
            """INSERT INTO rolling_jobs VALUES(?,?,?,?,1,'running',?,NULL)
             ON CONFLICT(site,slot,version) DO UPDATE SET token=excluded.token,
             attempts=attempts+1,state='running',next_try=excluded.next_try,error=NULL
             WHERE state!='done' AND attempts<? AND next_try<=?""",
            (site, slot, version, token, lease, attempts, db.utc_iso(now)),
        )
        if r.rowcount:
            _record_event(con, site, slot, version, now)
            return token
        return None


def complete_issue(con, site, slot, version, token, now):
    """Fence stale workers. Run inside the same write transaction as the forecast."""
    done = con.execute(
        """UPDATE rolling_jobs SET state='done',next_try=?,error=NULL
           WHERE site=? AND slot=? AND version=? AND token=? AND state='running'
           AND next_try>?""",
        (db.utc_iso(now), site, slot, version, token, db.utc_iso(now)),
    )
    if not done.rowcount:
        raise RuntimeError("Forecast lease expired or replaced")
    _record_event(con, site, slot, version, now)


def retry(site, slot, version, token, now, error: Exception):
    """Keep only the exception type. A replaced attempt cannot reset its successor."""
    with db.connection() as con:
        changed = con.execute(
            """UPDATE rolling_jobs SET state='retry',next_try=?,error=?
               WHERE site=? AND slot=? AND version=? AND token=? AND state='running'""",
            (db.utc_iso(now + pd.Timedelta(minutes=2)), type(error).__name__,
             site, slot, version, token),
        )
        if changed.rowcount:
            _record_event(con, site, slot, version, now)


def restore_snapshot(
    con: sqlite3.Connection, site: str, slot: pd.Timestamp, version: str, mode: str,
    *, feature_version: str = FEATURE_VERSION, require_integrity: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Read one versioned issue, verify both stored hashes and reconstruct local times."""
    row = con.execute(
        """SELECT issued,settings,sha256,payload FROM rolling_issues
           WHERE site=? AND slot=? AND version=? AND mode=? AND feature_version=?""",
        (site, db.utc_iso(slot), version, mode, feature_version),
    ).fetchone()
    if row is None:
        raise KeyError("No matching issue")
    issued, settings, digest, blob = row
    meta = json.loads(settings)
    expected = meta.pop("issue_sha256", None)
    if expected is None and require_integrity:
        raise ValueError("Legacy snapshot has no issue checksum")
    if expected is not None and expected != _issue_digest(
        site, db.utc_iso(slot), version, mode, issued, feature_version, digest, meta
    ):
        raise ValueError("Issue checksum mismatch")
    meta["issue_verified"] = expected is not None
    if pd.Timestamp(issued) >= slot:
        raise ValueError("Forecast was issued after the target began")
    raw = zlib.decompress(blob)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Snapshot checksum mismatch")
    data = json.loads(raw)
    index = pd.to_datetime(data["index"], utc=True).tz_convert(meta["zone"])
    if not index.equals(
        pd.date_range(slot.tz_convert(meta["zone"]), periods=meta["hours"], freq="h")
    ):
        raise ValueError("Inconsistent snapshot grid")
    frame = pd.DataFrame(data["data"], index=index, columns=data["columns"])
    if "weather" in meta:
        key = meta["weather"]["sha256"]
        weather = con.execute(
            "SELECT compressed_json FROM rolling_weather WHERE sha256=?", (key,)
        ).fetchone()
        if (
            not weather
            or hashlib.sha256(zlib.decompress(weather[0])).hexdigest() != key
        ):
            raise ValueError("Weather payload missing or corrupt")
    meta.update(
        issued_utc=issued, version=version, site=site, feature_version=feature_version
    )
    frame.attrs.update(
        capacity=meta["capacity_kw"],
        climate=meta["climate"],
        irradiance=meta["irradiance"],
    )
    return frame, meta
