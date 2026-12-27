"""Read-only access to the selected site's rolling forecast job history."""

from contextlib import closing
from datetime import datetime
import sqlite3
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Security
from fastapi.security import HTTPBearer
from pydantic import BaseModel

from app.components.activity import db_path
from src.registry import list_sites

router = APIRouter(prefix="/sites", tags=["sites"])
bearer = HTTPBearer(auto_error=False)


class JobEvent(BaseModel):
    slot: str
    version: str
    attempt: int
    state: Literal["running", "retry", "done"]
    at_utc: datetime


class JobHistory(BaseModel):
    site_id: str
    events: list[JobEvent]
    next_offset: int | None


@router.get(
    "/{site_id}/jobs",
    response_model=JobHistory,
    dependencies=[Security(bearer)],
    summary="Rolling forecast job events in recorded order",
    description="Requires local bearer policy and admin or explicit job_history permission for this site.",
)
def job_history(request: Request, site_id: str, limit: int = Query(25, ge=1, le=100),
                offset: int = Query(0, ge=0, le=2**63 - 1)) -> JobHistory:
    # Access middleware verifies the bearer and site. Disabled policy must never expose history.
    if not getattr(request.state, "job_history", False):
        raise HTTPException(503, detail={"error": "access_policy_required"})
    if site_id not in list_sites():
        raise HTTPException(404, detail={"error": "not_found"})
    path = db_path()
    rows = []
    try:
        if path.exists():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as con:
                con.row_factory = sqlite3.Row
                if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rolling_events'").fetchone():
                    rows = con.execute(
                        """SELECT slot,version,attempt,event AS state,at_utc FROM rolling_events
                           WHERE site=? ORDER BY id LIMIT ? OFFSET ?""", (site_id, limit + 1, offset)
                    ).fetchall()
    except (OSError, sqlite3.Error):
        raise HTTPException(503, detail={"error": "job_history_unavailable"}) from None
    return JobHistory(
        site_id=site_id,
        events=[JobEvent(**dict(row)) for row in rows[:limit]],
        next_offset=offset + limit if len(rows) > limit else None,
    )
