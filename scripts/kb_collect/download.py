"""Download every candidate PDF once (polite client, cached, resumable) into ``<cache>/docs/<id>.pdf``.

A seed document already on disk is hashed in place, never re-downloaded. A failed download (robots disallow, block,
challenge page, not found, too large) marks the row ``skipped:download_<reason>`` and is listed in skipped.csv; a
transient failure (network error, unreachable robots.txt, rate limit, HTTP 5xx) leaves the row a candidate so the
next run tries again.
"""

from __future__ import annotations

import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

from gridmind_rag.kb import cache_dir
from gridmind_rag.kb import manifest as M
from gridmind_rag.kb.files import doc_path, local_seed, sha256_file

from .http import Client

log = logging.getLogger("gridmind_rag.kb.download")


def download(limit: int | None = None, workers: int = 8) -> dict:
    rows = M.read()
    todo = [r for r in rows if r["status"] == "candidate" and r["synthetic"] != "true"]
    # interleave hosts so one slow host (arXiv: 15 s crawl delay) never starves the others
    by_host: dict[str, list[dict]] = {}
    for r in todo:
        by_host.setdefault(urlsplit(r["source_url"]).netloc or "local", []).append(r)
    order = []
    while any(by_host.values()):
        for h in list(by_host):
            if by_host[h]:
                order.append(by_host[h].pop(0))
    if limit:
        order = order[:limit]
    client = Client()
    (cache_dir() / "docs").mkdir(parents=True, exist_ok=True)
    stats = {"downloaded": 0, "skipped": 0, "transient": 0, "local": 0}
    skips: list[dict] = []
    changed: dict[str, dict] = {}
    lock = threading.Lock()
    done_since_save = [0]

    def one(r: dict) -> tuple[dict, str]:
        dst = doc_path(r["id"])
        seed = local_seed(r)
        if seed is not None:
            return r, f"local:{seed}"
        if dst.exists() and dst.stat().st_size:
            return r, "ok"
        res = client.get(r["source_url"], expect="pdf")
        if res.ok and res.path:
            shutil.copyfile(res.path, dst)
            res.path.unlink(missing_ok=True)  # keep one copy: the docs folder
            return r, "ok"
        return r, res.reason or "failed"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, r) for r in order]
        for f in as_completed(futs):
            r, outcome = f.result()
            with lock:
                if outcome.startswith("local:"):
                    p = Path(outcome.split(":", 1)[1])
                    r["sha256"], r["status"], r["notes"] = sha256_file(p), "downloaded", f"local file {p.name}"
                    stats["local"] += 1
                elif outcome == "ok":
                    r["sha256"], r["status"] = sha256_file(doc_path(r["id"])), "downloaded"
                    stats["downloaded"] += 1
                elif outcome.startswith(("transient", "robots_unreachable", "rate_limited", "http_5")):
                    stats["transient"] += 1
                else:
                    r["status"] = f"skipped:download_{outcome.split(' ')[0]}"
                    skips.append(
                        {
                            "id": r["id"],
                            "title": r["title"],
                            "source_url": r["source_url"],
                            "collector": r["collector"],
                            "stage": "download",
                            "reason": outcome,
                        }
                    )
                    stats["skipped"] += 1
                changed[r["id"]] = r
                done_since_save[0] += 1
                if done_since_save[0] >= 25:
                    _save(changed, skips)
                    done_since_save[0] = 0
    _save(changed, skips)
    return {**stats, "attempted": len(order)}


def _save(changed: dict[str, dict], skips: list[dict]) -> None:
    """Write back only the rows this run changed: rows another process (a collector, a build) updated are kept."""
    with M.LOCK:
        cur = {r["id"]: r for r in M.read()}
        for rid, r in changed.items():
            if rid in cur:
                cur[rid].update({k: r[k] for k in ("status", "sha256", "notes")})
        M.write(list(cur.values()))
        changed.clear()
        if skips:
            M.add_skipped(skips)
            skips.clear()
