"""Windows-safe file helpers: UTF-8 everywhere, atomic writes that retry while OneDrive or an indexer holds a lock."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def atomic_write_text(path: Path, text: str, retries: int = 8, delay_s: float = 0.25) -> None:
    """Write to a temp file in the same folder, then ``os.replace``. Retries PermissionError (OneDrive sync lock)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        last = None
        for i in range(retries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:          # file locked by sync client / AV scanner
                last = exc
                time.sleep(delay_s * (i + 1))
        raise last  # type: ignore[misc]
    finally:
        if os.path.exists(tmp):
            with contextlib.suppress(OSError):
                os.remove(tmp)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=False, default=str) + "\n")


def atomic_write_bytes(path: Path, data: bytes, retries: int = 8, delay_s: float = 0.25) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        last = None
        for i in range(retries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last = exc
                time.sleep(delay_s * (i + 1))
        raise last  # type: ignore[misc]
    finally:
        if os.path.exists(tmp):
            with contextlib.suppress(OSError):
                os.remove(tmp)


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def iter_jsonl(path: Path) -> Iterator[dict]:
    yield from read_jsonl(path)


def append_jsonl(path: Path, rows: Iterable[dict], retries: int = 8, delay_s: float = 0.25) -> None:
    """Append rows (one JSON object per line). Appends are retried on lock; each line is written in one call."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    last = None
    for i in range(retries):
        try:
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            return
        except PermissionError as exc:
            last = exc
            time.sleep(delay_s * (i + 1))
    raise last  # type: ignore[misc]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
