"""Cold-process lease recovery, issue replay and duplicate prevention on generated data."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.components import activity
from app.components.outlook_archive import claim, restore_snapshot
from scripts.backup_activity import backup
from src import registry
from src.config import CFG
from src.schema import ColumnMapping
from src.site_data import CLEAN_FILE, MAPPING_FILE
from src.site_outlook import first_hour

ROOT = Path(__file__).resolve().parents[1]
CHILD = """
from pathlib import Path
from types import SimpleNamespace
import sys
import pandas as pd
from src import registry
from scripts import rolling_worker
registry.CFG = SimpleNamespace(MODELS_DIR=Path(sys.argv[1]))
rolling_worker.clock = lambda: pd.Timestamp(sys.argv[2])
print(rolling_worker.tick("restart_probe"))
"""


def test_worker_restart_from_backup(tmp_path, monkeypatch):
    db = tmp_path / "original.db"
    sites = tmp_path / "models"
    monkeypatch.setattr(registry, "CFG", SimpleNamespace(MODELS_DIR=sites))
    monkeypatch.setenv(activity.DB_ENV, str(db))
    site = "restart_probe"
    version = "1.0.0"
    meta = dict(name="Generated", current_version=version, timezone="Asia/Kolkata",
                latitude=25, longitude=75, rated_capacity_w=4000,
                field_provenance={k: {"source": "read"} for k in ("latitude", "longitude")})
    directory = registry.register_site(site, meta).parent
    now = pd.Timestamp("2026-12-16T00:05:00Z")
    start = first_hour(now, meta["timezone"])
    times = pd.date_range(end=start - pd.Timedelta(hours=2), periods=24 * 30, freq="h")
    power = 3500 * np.maximum(0, np.sin(np.pi * (times.hour - 6) / 12))
    data = pd.DataFrame({CFG.TIME_COL: times.tz_localize(None), CFG.TARGET: power})
    data.to_parquet(directory / CLEAN_FILE, index=False)
    ColumnMapping(columns={k: k for k in data}, confirmed=True).save(directory / MAPPING_FILE)

    def run(path, minutes):
        env = dict(os.environ, SOLAR_COORDINATE_SHARING="never", SOLAR_ACTIVITY_DB=str(path))
        stamp = (now + pd.Timedelta(minutes=minutes)).isoformat()
        result = subprocess.run(
            [sys.executable, "-B", "-c", CHILD, str(sites), stamp], env=env, cwd=ROOT,
            capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip().splitlines()[-1]

    # A process exits after acquiring the lease without publishing a result.
    assert claim(site, activity.utc_iso(start), version, now, 3)
    assert run(db, 3) == "skipped"
    assert run(db, 11) == "done"
    restored = tmp_path / "restored.db"
    backup(db, restored)
    assert run(restored, 12) == "skipped"
    with closing(sqlite3.connect(restored)) as con:
        frame, info = restore_snapshot(con, site, start, version, "local", require_integrity=True)
        assert info["schedule"]["zone"] == "Asia/Kolkata"
        assert info["issued_utc"] == activity.utc_iso(now + pd.Timedelta(minutes=11))
        assert con.execute("SELECT count(*) FROM rolling_issues").fetchone()[0] == 1
        assert con.execute("SELECT attempt,event FROM rolling_events ORDER BY id").fetchall() == [
            (1, "running"), (2, "running"), (2, "done")
        ]
        values = con.execute("SELECT target,value FROM issued_values ORDER BY target").fetchall()
        assert len(values) == len(frame) == 720
        assert [r[0] for r in values] == [activity.utc_iso(t) for t in frame.index]
        np.testing.assert_allclose([r[1] for r in values], frame.kWh * 1000, atol=1e-9)
        assert 0 < frame.kWh.max() <= 4
