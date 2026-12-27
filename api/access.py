"""Optional local bearer policy. Reader scope covers named sites and optionally their job history."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re

from fastapi import Request
from fastapi.responses import JSONResponse

ENV_KEY = "GRIDMIND_ACCESS_POLICY"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Ambiguous access policy")
        result[key] = value
    return result


def deny(request: Request, rid: str) -> JSONResponse | None:
    policy = os.environ.get(ENV_KEY)
    if policy is None:
        return None

    def error(status: int, code: str):
        return JSONResponse(
            status_code=status,
            headers={"WWW-Authenticate": "Bearer"} if status == 401 else {},
            content={"error": code, "request_id": rid},
        )

    try:
        rules = json.loads(policy, object_pairs_hook=_unique)
        if not isinstance(rules, dict) or not rules:
            raise ValueError
        for key, rule in rules.items():
            if not re.fullmatch("[a-f0-9]{64}", key) or not isinstance(rule, dict):
                raise ValueError
            if rule.get("role") not in ("admin", "reader") or not isinstance(
                rule.get("sites", []), list
            ):
                raise ValueError
            if type(rule.get("job_history", False)) is not bool:
                raise ValueError
            if any(
                not isinstance(s, str) or not re.fullmatch("[a-zA-Z0-9_-]+", s)
                for s in rule.get("sites", [])
            ):
                raise ValueError
    except (ValueError, TypeError, RecursionError):
        return error(503, "access_policy_invalid")
    auth = request.headers.getlist("authorization")
    match = (
        re.fullmatch(r"Bearer ([a-zA-Z0-9_-]{32,256})", auth[0])
        if len(auth) == 1
        else None
    )
    if not match:
        return error(401, "authentication_required")
    digest = hashlib.sha256(match[1].encode("ascii")).hexdigest()
    principal = next(
        (rule for key, rule in rules.items() if hmac.compare_digest(key, digest)), None
    )
    if not principal:
        return error(401, "authentication_required")
    request.state.job_history = principal["role"] == "admin" or principal.get("job_history", False)
    if principal["role"] == "admin":
        return None
    target = re.fullmatch(r"/(?:api/v1/)?sites/([a-zA-Z0-9_-]+)", request.scope["path"])
    if request.method == "GET" and target and target[1] in principal.get("sites", []):
        return None
    jobs = re.fullmatch(r"/api/v1/sites/([a-zA-Z0-9_-]+)/jobs", request.scope["path"])
    if (request.method == "GET" and request.state.job_history and jobs
            and jobs[1] in principal.get("sites", [])):
        return None
    return error(403, "access_denied")
