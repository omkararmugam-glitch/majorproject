import hashlib
import json
import sqlite3
import zlib
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from app.components import activity
from app.components.outlook_archive import claim
from app.components.verification import save_outlook
from scripts import rolling_worker as worker

NOW = pd.Timestamp("2026-12-16T00:10Z")


@pytest.fixture(autouse=True)
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "jobs.db"))
    with activity.connection():
        pass


def frame():
    return pd.DataFrame(
        dict(kWh=0.5, low=0.3, high=0.7, weather=True, source="Weather", air_C=25.0),
        index=pd.date_range(NOW.ceil("h"), periods=720, freq="h"),
    )


def test_concurrent_first_issue_and_bounds():
    with ThreadPoolExecutor(2) as pool:
        counts = list(
            pool.map(
                lambda m: save_outlook(
                    "x", frame(), "v", NOW + pd.Timedelta(minutes=m)
                ),
                [0, 1],
            )
        )
    assert sorted(counts) == [0, 720]
    with activity.connection() as con:
        rows = con.execute("SELECT sha256,payload FROM rolling_issues").fetchall()
        assert len(rows) == 1
        digest, payload = rows[0]
        data = zlib.decompress(payload)
        assert hashlib.sha256(data).hexdigest() == digest
        assert {"air_C", "low", "high"} <= set(json.loads(data)["columns"])
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("UPDATE rolling_issues SET version='changed'")


def test_lease_recovery():
    assert claim("x", "s", "v", NOW, 2)
    assert not claim("x", "s", "v", NOW, 2)
    assert claim("x", "s", "v", NOW + pd.Timedelta(minutes=10), 2)
    assert not claim("x", "s", "v", NOW + pd.Timedelta(hours=1), 2)


def test_worker_restart_and_retry(monkeypatch):
    now = [NOW]
    monkeypatch.setattr(worker, "clock", lambda: now[0])
    monkeypatch.setattr(worker, "list_sites", lambda: ["x"])
    monkeypatch.setattr(worker, "site_metadata", lambda s: {"timezone": "UTC"})
    monkeypatch.setattr(worker, "has_geographic_coordinates", lambda m: True)
    monkeypatch.setattr(worker, "load_site_clean", lambda s: None)
    with pytest.raises(ValueError):
        worker.tick("other")

    def broken(*a):
        raise ValueError("private")

    monkeypatch.setattr(worker, "profile", broken)
    with pytest.raises(ValueError):
        worker.tick("x")
    assert worker.tick("x") == "skipped"
    now[0] += pd.Timedelta(minutes=3)
    monkeypatch.setattr(worker, "profile", lambda *a: (frame(), None))
    assert worker.tick("x") == "done"
    assert worker.tick("x") == "skipped"


def test_backup_restore_and_site_isolation(tmp_path):
    from contextlib import closing
    from scripts.backup_activity import backup
    from app.components.outlook_archive import restore_snapshot

    saved = frame().tz_convert("Asia/Kolkata")
    save_outlook("first", saved, "v1", NOW)
    target = tmp_path / "copy.db"
    backup(activity.db_path(), target)
    with pytest.raises(FileExistsError):
        backup(activity.db_path(), target)
    with closing(sqlite3.connect(target)) as copy:
        read, metadata = restore_snapshot(
            copy, "first", saved.index[0], "v1", "weather"
        )
        pd.testing.assert_frame_equal(saved, read, check_freq=False)
        assert metadata["site"] == "first"
        with pytest.raises(KeyError):
            restore_snapshot(copy, "other", saved.index[0], "v1", "weather")


def test_lease_takeover_fences_old_writer_and_late_failure():
    from app.components.outlook_archive import retry

    old = claim("x", "slot", "v", NOW, 3)
    later = NOW + pd.Timedelta(minutes=11)
    replacement = claim("x", "slot", "v", later, 3)
    assert replacement and old and replacement != old
    with pytest.raises(RuntimeError, match="lease"):
        save_outlook("x", frame(), "v", later, job=("slot", old))
    retry("x", "slot", "v", old, later, ValueError("private"))
    with activity.connection() as con:
        assert con.execute("SELECT count(*) FROM rolling_issues").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM issued_values").fetchone()[0] == 0
    assert save_outlook("x", frame(), "v", later, job=("slot", replacement)) == 720
    retry("x", "slot", "v", replacement, later, ValueError("private"))
    with activity.connection() as con:
        assert [tuple(r) for r in con.execute(
            "SELECT attempt,event,error FROM rolling_events ORDER BY id"
        )] == [(1, "running", None), (2, "running", None), (2, "done", None)]


def test_expired_without_successor_cannot_issue():
    lease = claim("x", "slot", "v", NOW, 3)
    expired = NOW + pd.Timedelta(minutes=10)
    with pytest.raises(RuntimeError, match="lease"):
        save_outlook("x", frame(), "v", expired, job=("slot", lease))
    assert claim("x", "slot", "v", expired, 3)


def test_write_failure_rolls_back_job_snapshot_and_predictions():
    lease = claim("x", "slot", "v", NOW, 3)
    with activity.connection() as con:
        con.execute("""CREATE TRIGGER fail_prediction BEFORE INSERT ON issued_values
                    BEGIN SELECT RAISE(ABORT,'injected storage failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        save_outlook("x", frame(), "v", NOW, job=("slot", lease))
    with activity.connection() as con:
        assert con.execute("SELECT state FROM rolling_jobs").fetchone()[0] == "running"
        for table in ("rolling_issues", "issued_values", "rolling_weather"):
            assert con.execute("SELECT count(*) FROM " + table).fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM rolling_events").fetchone()[0] == 1
        con.execute("DROP TRIGGER fail_prediction")
    assert save_outlook("x", frame(), "v", NOW, job=("slot", lease)) == 720


def test_duplicate_snapshot_cannot_append_changed_weather_mix():
    data = frame()
    assert save_outlook("x", data, "v", NOW) == 720
    data.iloc[0, data.columns.get_loc("weather")] = False
    data.iloc[0, data.columns.get_loc("kWh")] = 99
    assert save_outlook("x", data, "v", NOW + pd.Timedelta(minutes=1)) == 0
    with activity.connection() as con:
        assert con.execute("SELECT count(*) FROM issued_values").fetchone()[0] == 720
        assert con.execute("SELECT max(value) FROM issued_values").fetchone()[0] == 500


def test_worker_uses_verified_history_without_lookahead(monkeypatch):
    from app.components.outlook_archive import restore_snapshot
    from app.components.verification import extend_hourly_record
    from src.config import CFG
    from src.site_outlook import first_hour, profile

    meta = dict(timezone="Asia/Kolkata", latitude=25, longitude=75, current_version="v2",
                field_provenance={key: {"source": "read"} for key in ("latitude", "longitude")})
    start = first_hour(NOW, meta["timezone"])
    times = pd.date_range(end=start - pd.Timedelta(hours=8), periods=24 * 30, freq="h")
    rec = pd.DataFrame({CFG.TIME_COL: times, CFG.TARGET: 1000.0})
    original = rec.copy()
    monkeypatch.setattr(worker, "clock", lambda: NOW)
    monkeypatch.setattr(worker, "list_sites", lambda: ["x"])
    monkeypatch.setattr(worker, "site_metadata", lambda site: meta)
    monkeypatch.setattr(worker, "load_site_clean", lambda site: rec)
    verified = start - pd.Timedelta(hours=5)
    with activity.connection() as con:
        for sid, target, stamp in [
            ("x", verified, NOW),
            ("x", start - pd.Timedelta(hours=4), NOW + pd.Timedelta(minutes=1)),
            ("y", start - pd.Timedelta(hours=3), NOW),
            ("x", start - pd.Timedelta(hours=1), NOW),
            ("x", start - pd.Timedelta(hours=2, seconds=1), NOW),
        ]:
            t = activity.utc_iso(target)
            con.execute("INSERT INTO verified_readings VALUES(?,?,?,?,?,?,?)",
                        (sid, t, t, "W", 200, "test", activity.utc_iso(stamp)))
    data = extend_hourly_record("x", rec, start, as_of=NOW)
    assert len(data) == len(rec) + 1
    assert data[CFG.TARGET].iloc[-1] == 200
    expected, last = profile(data, meta, start)
    assert last == verified
    assert worker.tick("x", every_hours=6) == "done"
    assert worker.tick("x", every_hours=6) == "skipped"
    with activity.connection() as con:
        restored, info = restore_snapshot(con, "x", start, "v2", "local")
        assert info["schedule"]["last_reading_utc"] == activity.utc_iso(verified)
        assert info["schedule"]["every_hours"] == 6
        assert info["schedule"]["inputs_as_of_utc"] == activity.utc_iso(NOW)
        assert info["provider"] is None
        assert len(restored) == 720
        pd.testing.assert_frame_equal(expected, restored, check_freq=False)
    pd.testing.assert_frame_equal(original, rec)


def test_metadata_checksum_covers_version_and_issuance_without_rewriting_old_rows():
    from contextlib import closing
    from app.components.outlook_archive import restore_snapshot

    data = frame()
    save_outlook("x", data, "v", NOW)
    with activity.connection() as con, closing(sqlite3.connect(":memory:")) as copy:
        con.backup(copy)
        args = (copy, "x", data.index[0], "v", "weather")
        _, info = restore_snapshot(*args, require_integrity=True)
        assert info["issue_verified"]
        with pytest.raises(KeyError):
            restore_snapshot(*args, feature_version="other")
        # Simulate a damaged backup in memory only.
        copy.execute("DROP TRIGGER rolling_no_update")
        settings = json.loads(copy.execute("SELECT settings FROM rolling_issues").fetchone()[0])
        copy.execute("UPDATE rolling_issues SET issued=?", (activity.utc_iso(NOW - pd.Timedelta(hours=1)),))
        with pytest.raises(ValueError, match="checksum"):
            restore_snapshot(*args)
        settings.pop("issue_sha256")
        copy.execute("UPDATE rolling_issues SET settings=?", (json.dumps(settings),))
        assert not restore_snapshot(*args)[1]["issue_verified"]
        with pytest.raises(ValueError, match="Legacy"):
            restore_snapshot(*args, require_integrity=True)
