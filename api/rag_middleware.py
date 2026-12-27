"""HTTP plumbing for the GridMind RAG routes: request ids, CORS and a per-client rate limiter.

* Request id: taken from an incoming ``X-Request-ID`` header when it is a safe token (letters, digits, ``-_``,
  at most 64 characters), otherwise generated. Stored on ``request.state.request_id`` and returned in the
  ``X-Request-ID`` response header of every response.
* CORS: origins from ``GRIDMIND_CORS_ORIGINS`` (comma-separated; default: the local Streamlit app). Only GET and POST.
* Rate limit: in-memory sliding window of ``GRIDMIND_API_RPM_PER_CLIENT`` requests per minute per client address on
  the /rag routes; excess requests get HTTP 429 with a ``Retry-After`` header. Per process: behind several workers
  or a proxy, use a shared limiter at the gateway instead.
"""
from __future__ import annotations

import re
import threading
import time
import uuid
from collections import deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or "unknown"


def install(app: FastAPI, cors_origins: tuple | list) -> None:
    app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-Request-ID", "X-Admin-Token", "Authorization"],
                       expose_headers=["X-Request-ID", "Retry-After"])

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        request.state.request_id = rid if _SAFE_ID.match(rid) else uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = max(1, int(per_minute))
        self.hits: dict[str, deque] = {}
        self.lock = threading.Lock()

    def check(self, request: Request) -> None:
        key = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            q = self.hits.setdefault(key, deque())
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= self.per_minute:
                retry = max(1, int(60 - (now - q[0])) + 1)
                raise HTTPException(status_code=429, headers={"Retry-After": str(retry)},
                                    detail={"error": "rate_limited", "detail": f"more than {self.per_minute} "
                                            f"requests per minute from this client; retry after {retry} s",
                                            "request_id": request_id(request)})
            q.append(now)
