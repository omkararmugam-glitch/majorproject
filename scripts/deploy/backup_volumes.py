"""Write a gzipped tar of the databases and the forecast archive to stdout. Runs inside the api container:
    docker compose exec -T api python - < scripts/deploy/backup_volumes.py > backup.tar.gz
Each SQLite file is copied with sqlite3's online backup API, so a backup taken while the app writes is consistent.
"""
import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path

DB, ARCHIVE = Path("/data/db"), Path("/app/artifacts/live_sites")
with tempfile.TemporaryDirectory() as tmp, tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tar:
    for db in sorted(DB.glob("*.db")):
        copy = Path(tmp) / db.name
        src, dst = sqlite3.connect(f"file:{db}?mode=ro", uri=True), sqlite3.connect(copy)
        src.backup(dst)
        src.close(), dst.close()
        tar.add(copy, arcname=f"db/{db.name}")
    tar.add(ARCHIVE, arcname="forecast_archive")
