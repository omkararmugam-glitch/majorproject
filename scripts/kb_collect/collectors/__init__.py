"""Collectors: each finds candidate documents from one source's public API or publication list.

Every collector is restartable (``kb/state/<name>.json`` records each query's last finished page) and logs every
item it skips and why (``kb/state/<name>.skipped.jsonl``, merged into ``kb/skipped.csv``). A collector only proposes
candidates with their licence evidence; downloading and the quality checks come later.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable

from gridmind_rag.io_utils import atomic_write_json, read_json
from gridmind_rag.kb import STATE_DIR
from gridmind_rag.kb import manifest as M
from gridmind_rag.kb.licence import decide

from ..http import Client

log = logging.getLogger("gridmind_rag.kb.collect")


class Collector:
    name = "base"

    def __init__(self, client: Client | None = None):
        self.client = client or Client()
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.state_path = STATE_DIR / f"{self.name}.json"
        self.state = read_json(self.state_path, {}) or {}
        self.skip_log = STATE_DIR / f"{self.name}.skipped.jsonl"
        self.stats = {"requests_ok": 0, "requests_failed": 0, "candidates": 0, "skipped": 0}

    def save(self) -> None:
        self.state["stats"] = {k: self.state.get("stats", {}).get(k, 0) + v for k, v in self.stats.items()}
        self.stats = dict.fromkeys(self.stats, 0)
        atomic_write_json(self.state_path, self.state)

    def skip(self, item: dict, reason: str) -> None:
        self.stats["skipped"] += 1
        rec = {
            "id": item.get("id"),
            "title": item.get("title"),
            "source_url": item.get("source_url"),
            "collector": self.name,
            "stage": "collect",
            "reason": reason,
        }
        with open(self.skip_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def fetch_json(self, url: str):
        r = self.client.get(url, expect="json")
        if not r.ok:
            self.stats["requests_failed"] += 1
            log.warning("%s: %s -> %s", self.name, url, r.reason)
            return None
        self.stats["requests_ok"] += 1
        try:
            return r.json()
        except ValueError:
            return None

    def admit(self, rows: Iterable[dict]) -> list[dict]:
        """Licence gate at collection time; the rest are logged as skipped."""
        out = []
        for r in rows:
            ok, why = decide(r.get("licence"), r.get("title"), r.get("publisher"))
            if ok:
                r.setdefault("status", "candidate")
                r.setdefault("synthetic", False)
                r["collector"] = self.name
                out.append(r)
                self.stats["candidates"] += 1
            else:
                self.skip(r, why)
        return out

    def run(self) -> dict:
        added = known = 0
        for batch in self.batches():
            a, k = M.merge(self.admit(batch))
            added, known = added + a, known + k
            self.save()
        self.save()
        return {"collector": self.name, "added": added, "already_known": known, **self.state.get("stats", {})}

    def batches(self) -> Iterable[list[dict]]:
        raise NotImplementedError


def flush_skips() -> int:
    """Merge every collector's skip log into kb/skipped.csv."""
    items = []
    for p in sorted(STATE_DIR.glob("*.skipped.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
    M.add_skipped(items)
    return len(items)


def registry() -> dict:
    from .iea_pvps import IeaPvps
    from .india import India
    from .nist import Nist
    from .openalex import OpenAlex
    from .osti import Osti
    from .seed import Seed

    return {c.name: c for c in (Seed, Osti, OpenAlex, IeaPvps, India, Nist)}
