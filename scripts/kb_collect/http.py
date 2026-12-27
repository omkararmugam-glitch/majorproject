"""A polite HTTP client: robots.txt, per-host crawl delay, a descriptive User-Agent, a disk cache, no circumvention.

* robots.txt is read once per host with this client's User-Agent. 4xx: no rules (allowed); 5xx or unreachable:
  everything on that host is treated as disallowed (RFC 9309).
* Each host gets at most one request START per ``max(crawl-delay, DEFAULT_DELAY)`` seconds (threads share the clock),
  and at most ``PER_HOST`` transfers in flight at once.
* 401/403/451, a login/challenge page instead of the expected file, or a robots disallow: the URL is SKIPPED and the
  reason returned. 429/503: one wait for ``Retry-After`` (at most 120 s), then skipped. Nothing is retried with other
  headers, other user agents or mirrors.
* Responses are cached under ``<cache>/http`` by URL hash, so a rerun never refetches what it already has.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import urllib.robotparser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from gridmind_rag.kb import USER_AGENT, cache_dir

log = logging.getLogger("gridmind_rag.kb.http")
DEFAULT_DELAY = 2.0
MAX_BYTES = 150 * 1024 * 1024
ACCEPT = {"json": "application/json", "pdf": "application/pdf,*/*;q=0.8", "html": "text/html,*/*;q=0.8"}
# lower bounds; robots crawl-delay wins when larger. OSTI robots.txt sets none for generic agents (1 s for Yandex).
HOST_DELAY = {"api.openalex.org": 1.0, "www.osti.gov": 1.0}
PER_HOST = 6  # concurrent transfers per host; starts stay paced by the delay above


@dataclass
class Fetched:
    ok: bool
    url: str
    status: int | None = None
    content_type: str = ""
    path: Path | None = None  # body on disk
    reason: str = ""  # why not ok (blocked, robots_disallowed, not_found, ...)
    cached: bool = False

    def text(self) -> str:
        return self.path.read_text(encoding="utf-8", errors="replace") if self.path else ""

    def json(self):
        return json.loads(self.text())


class Client:
    def __init__(self, root: Path | None = None, timeout: float = 60.0):
        self.root = Path(root or cache_dir()) / "http"
        self.root.mkdir(parents=True, exist_ok=True)
        self.http = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True)
        self.robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self.last: dict[str, float] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.slots: dict[str, threading.Semaphore] = {}
        self.guard = threading.Lock()

    # ------------------------------------------------------------------ robots and pacing
    def _lock(self, host: str) -> threading.Lock:
        with self.guard:
            self.slots.setdefault(host, threading.Semaphore(PER_HOST))
            return self.locks.setdefault(host, threading.Lock())

    def _robots(self, scheme: str, host: str) -> urllib.robotparser.RobotFileParser | None:
        """None = the host is unreachable or erroring: treat as disallowed."""
        if host in self.robots:
            return self.robots[host]
        rp = urllib.robotparser.RobotFileParser()
        for attempt in range(3):  # a reset or timeout is retried before calling it unreachable
            try:
                r = self.http.get(f"{scheme}://{host}/robots.txt")
            except httpx.HTTPError:
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code >= 500:
                rp = None
            elif r.status_code >= 400:
                rp.parse([])
            else:
                rp.parse(r.text.splitlines())
            break
        else:
            rp = None
        self.robots[host] = rp
        return rp

    def delay(self, host: str) -> float:
        rp = self.robots.get(host)
        cd = rp.crawl_delay(USER_AGENT) if rp else None
        return max(float(cd or 0), HOST_DELAY.get(host, DEFAULT_DELAY))

    def allowed(self, url: str) -> bool:
        u = urlsplit(url)
        rp = self._robots(u.scheme, u.netloc)
        return bool(rp and rp.can_fetch(USER_AGENT, url))

    # ------------------------------------------------------------------ fetch
    def _key(self, url: str, expect: str | None) -> Path:
        return self.root / hashlib.sha256(f"{expect or ''}|{url}".encode()).hexdigest()

    def get(self, url: str, expect: str | None = None, refresh: bool = False) -> Fetched:
        """``expect``: "pdf" or "json"/"html"; a body of another kind (a challenge or login page) is a skip."""
        key = self._key(url, expect)
        meta_p, body_p = key.with_suffix(".json"), key.with_suffix(".body")
        if meta_p.exists() and not refresh:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            return Fetched(
                m["ok"],
                url,
                m.get("status"),
                m.get("content_type", ""),
                body_p if body_p.exists() else None,
                m.get("reason", ""),
                cached=True,
            )
        u = urlsplit(url)
        if u.scheme not in ("http", "https"):
            return self._store(meta_p, Fetched(False, url, reason="bad_scheme"))
        if not self.allowed(url):
            rp = self.robots.get(u.netloc)
            if rp is None:  # unreachable is transient: not cached, retried next run
                return Fetched(False, url, reason="robots_unreachable")
            return self._store(meta_p, Fetched(False, url, reason="robots_disallowed"))
        host = u.netloc
        lock = self._lock(host)
        with self.slots[host]:
            with lock:  # pace request starts
                wait = self.last.get(host, 0) + self.delay(host) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self.last[host] = time.monotonic()
            res = self._fetch(url, body_p, expect)
            if res.status in (429, 503) and not res.ok:
                time.sleep(min(120.0, float(res.reason.split(":")[-1] or 30)))
                with lock:
                    self.last[host] = time.monotonic()
                res = self._fetch(url, body_p, expect)
                if not res.ok:
                    res.reason = "rate_limited"
        if res.reason.startswith("transient") or res.reason == "rate_limited" or (res.status or 0) >= 500:
            return res  # timeouts, resets, rate limits and server errors: a rerun tries again
        return self._store(meta_p, res)

    def _fetch(self, url: str, body_p: Path, expect: str | None) -> Fetched:
        try:
            headers = {"Accept": ACCEPT[expect]} if expect in ACCEPT else {}
            with self.http.stream("GET", url, headers=headers) as r:
                ct = r.headers.get("content-type", "").split(";")[0].strip().lower()
                if r.status_code in (429, 503):
                    ra = r.headers.get("retry-after", "30")
                    return Fetched(False, url, r.status_code, ct, reason=f"retry:{ra if ra.isdigit() else 30}")
                if r.status_code in (401, 403, 451):
                    return Fetched(False, url, r.status_code, ct, reason="blocked")
                if r.status_code == 404 or r.status_code == 410:
                    return Fetched(False, url, r.status_code, ct, reason="not_found")
                if r.status_code >= 400:
                    return Fetched(False, url, r.status_code, ct, reason=f"http_{r.status_code}")
                n = 0
                tmp = body_p.with_suffix(".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_bytes(1 << 16):
                        n += len(chunk)
                        if n > MAX_BYTES:
                            fh.close()
                            tmp.unlink(missing_ok=True)
                            return Fetched(False, url, r.status_code, ct, reason="too_large")
                        fh.write(chunk)
                tmp.replace(body_p)
        except httpx.HTTPError as exc:
            return Fetched(False, url, reason=f"transient:{type(exc).__name__}")
        if expect == "pdf":
            with open(body_p, "rb") as fh:
                head = fh.read(1024)
            if b"%PDF" not in head:
                body_p.unlink(missing_ok=True)
                return Fetched(False, url, r.status_code, ct, reason="not_pdf (html/challenge page returned)")
        return Fetched(True, str(r.url), r.status_code, ct, body_p)

    @staticmethod
    def _store(meta_p: Path, res: Fetched) -> Fetched:
        meta_p.write_text(
            json.dumps(
                {
                    "ok": res.ok,
                    "status": res.status,
                    "content_type": res.content_type,
                    "reason": res.reason,
                    "final_url": res.url,
                }
            ),
            encoding="utf-8",
        )
        return res
