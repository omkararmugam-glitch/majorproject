"""Copy a local activity DB without replacing existing destinations or touching live rows."""

from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
import sqlite3


def backup(source: Path, destination: Path) -> None:
    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    ) as original:
        if not original.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='issued_values'"
        ).fetchone():
            raise ValueError("No GridMind issue archive in this database")
        # Reserve exclusively. A failed attempt leaves the copy for diagnosis.
        destination.touch(exist_ok=False)
        with closing(sqlite3.connect(destination)) as copy:
            original.backup(copy)
            if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Copy failed the SQLite integrity check")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    from app.components.activity import db_path

    backup(db_path(), args.destination)
    print("Backup completed and SQLite integrity verified.")
