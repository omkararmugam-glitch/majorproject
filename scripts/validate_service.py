"""Offline HTTP contract validation across concurrent, differently scoped clients."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import math
import os
import platform
import secrets
import socket
import tempfile
from pathlib import Path
import time
from collections import Counter
from unittest.mock import patch

import httpx
import numpy as np
import psutil

from api.access import ENV_KEY
from api.main import app

SITE = "hit_2010"
ROUNDS = 30
CLIENTS = 10


@asynccontextmanager
async def endpoint(loopback):
    if not loopback:
        yield "http://testserver"
        return

    import uvicorn

    if not os.environ.get(ENV_KEY):
        raise RuntimeError("Loopback validation requires an access policy")
    # Bind before startup to reserve only a system-assigned local port. No public listener.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan="off", access_log=False,
            log_config=None, proxy_headers=False, ws="none", timeout_graceful_shutdown=5,
        )
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Local listener failed to start")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=10)


async def check_recovery(base_url, credentials):
    path = "/api/v1/sites/" + SITE + "/jobs"
    async with httpx.AsyncClient(base_url=base_url, trust_env=False) as client:
        for key, status in [(None, 401), ("other", 403), ("reader", 200)]:
            headers = {"Authorization": "Bearer " + credentials[key]} if key else {}
            response = await client.get(path, headers=headers)
            if (response.status_code != status or not response.headers.get("X-Request-ID")
                    or "no-store" not in response.headers.get("Cache-Control", "")):
                raise RuntimeError("Unexpected job history status or headers")
            if any(value in response.text for value in [*credentials.values(), "private_marker"]):
                raise RuntimeError("Private information returned")
            payload = response.json()
            if status != 200:
                if set(payload) != {"error", "request_id"}:
                    raise RuntimeError("Denial returned extra information")
                continue
            if payload["site_id"] != SITE or [e["state"] for e in payload["events"]] != ["running", "retry"]:
                raise RuntimeError("Job history did not survive recovery")
            return payload


async def exercise(*, loopback=False, preload=False):
    """A separate workload from the metadata timing test. No external endpoints."""
    preload_ms = checks_ms = None
    if preload:
        t0 = time.perf_counter()
        from src.predict import _model
        _model("conditional_env", SITE)
        preload_ms = 1000 * (time.perf_counter() - t0)
        from api.deps import warm_input_checks
        t0 = time.perf_counter()
        warm_input_checks()
        checks_ms = 1000 * (time.perf_counter() - t0)
    credentials = {k: secrets.token_urlsafe(36) for k in ("owner", "reader", "other")}
    policies = {
        "owner": {"role": "admin"},
        "reader": {"role": "reader", "sites": [SITE], "job_history": True},
        "other": {"role": "reader", "sites": ["unrelated"]},
    }
    policy = {
        hashlib.sha256(credentials[k].encode()).hexdigest(): v
        for k, v in policies.items()
    }

    # Construct clients before the measured burst so TLS context setup in one client
    # cannot block other clients' requests on the shared event loop.
    ready = asyncio.Barrier(CLIENTS)
    starts, finishes = [], []

    async def client(index, base_url):
        result = []
        async with httpx.AsyncClient(
            transport=None if loopback else httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url=base_url,
            trust_env=False,
            timeout=30,

        ) as session:
            await asyncio.wait_for(ready.wait(), timeout=30)
            starts.append(time.perf_counter())
            for r in range(ROUNDS):
                case = (r + index) % 6
                prefix = "/api/v1" if r % 2 else ""
                role = ["reader", "owner", "owner", "other", "reader", "owner"][case]
                method = "POST" if case in (1, 2, 4) else "GET"
                path = "/predict/conditional" if method == "POST" else "/sites/" + SITE
                headers = {"Authorization": "Bearer " + credentials[role]}
                body = {
                    "site_id": SITE,
                    "gt": 50 if case == 2 else 800,
                    "temp_mid_avg": 20 if case == 2 else 50,
                    "tamb": 18 if case == 2 else 32,
                    "ws": 2.5,
                }
                started = time.perf_counter()
                res = await session.request(
                    method,
                    prefix + path,
                    headers=headers,
                    json=body if method == "POST" else None,
                )
                latency = 1000 * (time.perf_counter() - started)
                valid = res.status_code == (403 if case in (3, 4) else 200)
                try:
                    payload = res.json()
                    if case in (3, 4):
                        valid &= (
                            payload.get("error") == "access_denied"
                            and "coordinates" not in payload
                            and "predicted_pmax" not in payload
                        )
                    elif method == "POST":
                        value = payload["predicted_pmax"]
                        valid &= (
                            (value is None and payload["in_domain"] is False)
                            if case == 2
                            else (math.isfinite(value) and value > 0)
                        )
                    else:
                        valid &= payload["site_id"] == SITE and payload[
                            "forecast_horizons_minutes"
                        ] == [10, 30, 60]
                except (ValueError, TypeError, KeyError):
                    valid = False
                valid &= not any(c in res.text for c in credentials.values())
                valid &= bool(res.headers.get("X-Request-ID"))
                valid &= "no-store" in res.headers.get("Cache-Control", "")
                result.append((case, res.status_code, bool(valid), latency, r))
            finishes.append(time.perf_counter())
        return result

    with patch.dict(
        os.environ, {ENV_KEY: json.dumps(policy), "SOLAR_COORDINATE_SHARING": "never"}
    ):
        if loopback:
            import pandas as pd
            from api.rag_middleware import RateLimiter
            from app.components import activity
            from app.components.outlook_archive import claim, retry
            from scripts.backup_activity import backup

            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "source.sqlite"
                copy = Path(temp) / "copy.sqlite"
                os.environ[activity.DB_ENV] = str(path)
                now = pd.Timestamp("2026-12-17T00:00Z")
                token = claim(SITE, "sample", "demo", now, 3)
                retry(SITE, "sample", "demo", token, now, ValueError("private_marker"))
                claim("unrelated", "private_marker", "demo", now, 3)
                with patch.object(app.state, "limiter", RateLimiter(300)):
                    async with endpoint(True) as url:
                        batches = await asyncio.gather(*(client(i, url) for i in range(CLIENTS)))
                backup(path, copy)
                before = None
                for db in (path, copy):
                    os.environ[activity.DB_ENV] = str(db)
                    with patch.object(app.state, "limiter", RateLimiter(300)):
                        async with endpoint(True) as url:
                            after = await check_recovery(url, credentials)
                    if before is not None and before != after:
                        raise RuntimeError("Recovered history changed")
                    before = after
        else:
            async with endpoint(False) as url:
                batches = await asyncio.gather(*(client(i, url) for i in range(CLIENTS)))
    rows = [item for group in batches for item in group]
    duration = max(finishes) - min(starts)
    accepted = [r for r in rows if r[0] not in (3, 4)]
    latencies = [r[3] for r in accepted]
    mismatches = sum(not r[2] for r in rows)
    def distribution(samples):
        return dict(zip(["p50", "p95", "p99"], np.percentile(samples, [50, 95, 99]).tolist()))

    return dict(
        scope=("Loopback HTTP, real conditional inference, temporary job DB, no TLS or API lifespan"
               if loopback else "In-process ASGI with real conditional inference, no transport or deployment"),
        recovery_http_checks=6 if loopback else 0,
        conditional_model_preload_ms=preload_ms,
        input_checks_preload_ms=checks_ms,
        metadata_ms=distribution([r[3] for r in accepted if r[0] in (0, 5)]),
        inference_ms=distribution([r[3] for r in accepted if r[0] in (1, 2)]),
        after_first_cycle_ms=distribution([r[3] for r in accepted if r[4] >= 6]),
        clients=CLIENTS,
        checks=len(rows),
        request_window_s=duration,
        requests_per_s=len(rows) / duration,
        error_rate=mismatches / len(rows),
        allowed=len(accepted),
        denial_checks=len(rows) - len(accepted),
        status_counts=dict(Counter(r[1] for r in rows)),
        failures=mismatches,
        allowed_errors=sum(not r[2] for r in accepted),
        denial_errors=sum(not r[2] and r[0] in (3, 4) for r in rows),
        allowed_ms=distribution(latencies),
        peak_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None),
        platform=platform.system(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loopback", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preload", action="store_true")
    args = parser.parse_args()
    report = asyncio.run(exercise(loopback=args.loopback, preload=args.preload))
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(int(report["failures"] > 0))
