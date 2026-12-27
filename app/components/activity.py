"""Activity history: questions asked, performance-model runs and forecasts made, documents ingested. SQLite at ``data/activity.db``.

Written by the dashboard only, never by ``src/``. History is a convenience, never load-bearing:

* the database is created on first use; a corrupt or unreadable file is moved aside and recreated empty;
* every public write swallows its own failure (logged) so a page never breaks because history could not be saved;
* reopening a past question reads the stored turn; nothing is re-run and no call is spent.

What is stored, and what is not:

* ``queries``: one row per COMPLETED question (answered, partial or abstained). A technical failure (the LLM call
  failed, an exception) is an ERROR, kept in ``errors``; recording it as an abstention would corrupt the abstention
  statistics, as ``LLM_UNAVAILABLE`` once did. Evidence is stored by id (``chunk_id`` for passages), never passage
  text: passages live in the chunk store and are re-read from it on reopen. ``trace`` holds the rest of the turn
  (routing, node path, claims and verdicts, confidence, calls) with passage text removed.
* ``predictions`` (table name): one row per performance-model run or forecast, hard out-of-domain rejections
  included, stored WITHOUT a number.
  ``actual_pmax`` is filled later (CSV upload) for model-versus-actual comparison.
* ``ingestions``: the corpus record, synced from ``sources.csv``, the files on disk and the chunk store; documents
  that did not make it into the index stay listed with the reason.

Rows are kept indefinitely. The path can be redirected with ``SOLAR_ACTIVITY_DB`` (tests).
"""
from __future__ import annotations

import copy
import csv
import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from app.components import pipeline as P  # noqa: F401  (puts the project root on sys.path)
from src.config import CFG, PROJECT_ROOT

log = logging.getLogger(__name__)

DB_ENV = "SOLAR_ACTIVITY_DB"
DEFAULT_DB = PROJECT_ROOT / "data" / "activity.db"
EVALUATION = PROJECT_ROOT / "artifacts" / "evaluation"
KB = PROJECT_ROOT / "data" / "knowledge_base"
CHUNKS = CFG.KB_INDEX_META.parent / "kb_chunks.parquet"
PAGES = CFG.KB_INDEX_META.parent / "kb_pages.parquet"
HARD = {"gt_below_100", "physically_inconsistent"}
OUTCOMES = ("answered", "partial", "abstained")
ACTUAL_TOLERANCE = pd.Timedelta(minutes=5)   # a measured row this close to a forecast's target time matches it

COLUMNS = {
    "queries": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "ts": "TEXT NOT NULL", "site_id": "TEXT", "question": "TEXT NOT NULL",
        "route": "TEXT", "route_rationale": "TEXT",
        "outcome": "TEXT NOT NULL CHECK (outcome IN ('answered','partial','abstained'))", "abstain_code": "TEXT",
        "confidence": "REAL", "n_claims": "INTEGER", "n_verified": "INTEGER", "evidence_ids": "TEXT",
        "answer_text": "TEXT", "calls": "INTEGER", "tokens": "INTEGER", "latency_ms": "INTEGER",
        "model_version": "TEXT", "corpus_version": "TEXT", "trace_id": "TEXT", "trace": "TEXT",
        "provenance": "TEXT DEFAULT 'PREDICTED'"},                    # an agent answer is model output
    "predictions": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "ts": "TEXT NOT NULL", "site_id": "TEXT", "mode": "TEXT",
        "inputs": "TEXT", "predicted_pmax": "REAL", "interval_low": "REAL", "interval_high": "REAL",
        "expected_mae": "REAL", "extrapolated": "INTEGER", "in_domain": "INTEGER", "ood_reasons": "TEXT",
        "weather_source": "TEXT", "model_name": "TEXT", "model_version": "TEXT", "actual_pmax": "REAL",
        "actual_source": "TEXT", "provenance": "TEXT DEFAULT 'PREDICTED'"},
    "ingestions": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "ts": "TEXT NOT NULL", "doc_id": "TEXT NOT NULL", "filename": "TEXT",
        "title": "TEXT", "publisher": "TEXT", "year": "INTEGER", "tier": "INTEGER", "family": "TEXT", "pages": "INTEGER",
        "chunks": "INTEGER", "status": "TEXT NOT NULL CHECK (status IN ('indexed','rejected','superseded'))",
        "reason": "TEXT", "corpus_version": "TEXT"},
    # technical failures: kept apart so they never count as abstentions
    "errors": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "ts": "TEXT NOT NULL", "site_id": "TEXT", "question": "TEXT",
        "kind": "TEXT", "detail": "TEXT"},
    # the cleaning layer: every excluded row, with its reason and the rule version. Never deleted (trigger below).
    "quarantine": {
        "row_id": "INTEGER PRIMARY KEY AUTOINCREMENT", "source_table": "TEXT NOT NULL", "timestamp_utc": "TEXT",
        "site_id": "TEXT", "reason": "TEXT NOT NULL", "rule_version": "TEXT NOT NULL", "excluded_at": "TEXT NOT NULL",
        "values_json": "TEXT", "provenance": "TEXT"},
    # live sites: the forecast archive. APPEND-ONLY (triggers below); one row per (mode, site, issue, target, model,
    # tier); horizon_min is derived from the two timestamps (CHECK); only the actual_* columns are ever filled later.
    "forecasts": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "mode": "TEXT NOT NULL CHECK (mode IN ('replay','live'))",
        "site_id": "TEXT NOT NULL", "issue_time_utc": "TEXT NOT NULL", "target_time_utc": "TEXT NOT NULL",
        "horizon_min": "INTEGER NOT NULL CHECK (horizon_min = CAST(ROUND((julianday(target_time_utc) - "
                       "julianday(issue_time_utc)) * 1440) AS INTEGER) AND horizon_min > 0)",
        "predicted_w": "REAL", "interval_low": "REAL", "interval_high": "REAL", "alpha": "REAL",
        "model_name": "TEXT NOT NULL", "model_version": "TEXT", "site_state": "TEXT NOT NULL",
        "weather_tier": "TEXT NOT NULL", "weather_source": "TEXT", "weather_resolution": "TEXT",
        "grid_lat": "REAL", "grid_lon": "REAL", "grid_distance_km": "REAL", "grid_elevation_m": "REAL",
        "requested_elevation_m": "REAL", "notes": "TEXT",
        "provenance": "TEXT DEFAULT 'PREDICTED'", "in_metrics": "INTEGER DEFAULT 1", "cleaning_record": "TEXT",
        "actual_w": "REAL", "actual_source": "TEXT", "actual_attached_at": "TEXT"},
    # events recorded by a PERSON (never derived from residuals). APPEND-ONLY: a correction is a new row naming the row
    # it corrects (``corrects``); a withdrawal is a correction with kind 'withdrawn'.
    "events": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "site_id": "TEXT NOT NULL", "start_utc": "TEXT NOT NULL",
        "end_utc": "TEXT NOT NULL",
        "kind": "TEXT NOT NULL CHECK (kind IN ('maintenance','cleaning','outage','replacement','curtailment','other',"
                "'withdrawn'))",
        "note": "TEXT", "recorded_by": "TEXT NOT NULL", "recorded_at": "TEXT NOT NULL", "corrects": "INTEGER"},
    # one row per scheduler run, written when the run ends (completed = 0 when it raised)
    "replay_runs": {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT", "site_id": "TEXT NOT NULL", "mode": "TEXT NOT NULL",
        "started_at": "TEXT NOT NULL", "ended_at": "TEXT", "range_start_utc": "TEXT", "range_end_utc": "TEXT",
        "model_version": "TEXT", "issued": "INTEGER", "inserted": "INTEGER", "actuals_attached": "INTEGER",
        "completed": "INTEGER NOT NULL", "error": "TEXT"},
}
FORECAST_FIELDS = tuple(c for c in COLUMNS["forecasts"] if c not in ("id", "actual_w", "actual_source",
                                                                     "actual_attached_at"))
SCHEMA = "\n".join(f"CREATE TABLE IF NOT EXISTS {t} ({', '.join(f'{c} {d}' for c, d in cols.items())});"
                   for t, cols in COLUMNS.items()) + """
CREATE TABLE IF NOT EXISTS issued_values (
    site TEXT NOT NULL, product TEXT NOT NULL, issued TEXT NOT NULL, target TEXT NOT NULL, until_utc TEXT NOT NULL,
    unit TEXT NOT NULL, value REAL, status TEXT NOT NULL, version TEXT NOT NULL, source TEXT NOT NULL,
    CHECK (issued < target AND target <= until_utc),
    PRIMARY KEY (site, target, product, issued, version, unit)
);
CREATE TABLE IF NOT EXISTS verified_readings (
    site TEXT NOT NULL, target TEXT NOT NULL, until_utc TEXT NOT NULL, unit TEXT NOT NULL,
    actual REAL NOT NULL CHECK(actual >= 0), source TEXT NOT NULL, attached TEXT NOT NULL,
    PRIMARY KEY (site, target, until_utc, unit)
);
CREATE TRIGGER IF NOT EXISTS issued_no_update BEFORE UPDATE ON issued_values
    BEGIN SELECT RAISE(ABORT, 'issued forecasts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS issued_no_delete BEFORE DELETE ON issued_values
    BEGIN SELECT RAISE(ABORT, 'issued forecasts are immutable'); END;
CREATE INDEX IF NOT EXISTS predictions_site ON predictions (site_id, id);
CREATE INDEX IF NOT EXISTS ingestions_ts ON ingestions (ts);
CREATE UNIQUE INDEX IF NOT EXISTS quarantine_once ON quarantine (source_table, timestamp_utc, site_id, reason, rule_version);
CREATE TRIGGER IF NOT EXISTS quarantine_no_delete BEFORE DELETE ON quarantine
    BEGIN SELECT RAISE(ABORT, 'quarantine rows are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS quarantine_no_update BEFORE UPDATE ON quarantine
    BEGIN SELECT RAISE(ABORT, 'quarantine rows are never edited'); END;
CREATE UNIQUE INDEX IF NOT EXISTS forecasts_one_per_version
    ON forecasts (mode, site_id, issue_time_utc, target_time_utc, model_name, COALESCE(model_version, ''), weather_tier);
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
    BEGIN SELECT RAISE(ABORT, 'events are never deleted: record a correction'); END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
    BEGIN SELECT RAISE(ABORT, 'events are never edited: record a correction'); END;
CREATE TRIGGER IF NOT EXISTS replay_runs_no_change BEFORE UPDATE ON replay_runs
    BEGIN SELECT RAISE(ABORT, 'replay runs are recorded once'); END;
CREATE INDEX IF NOT EXISTS forecasts_target ON forecasts (site_id, mode, target_time_utc);
CREATE TRIGGER IF NOT EXISTS forecasts_no_delete BEFORE DELETE ON forecasts
    BEGIN SELECT RAISE(ABORT, 'forecasts are append-only: rows are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS forecasts_append_only BEFORE UPDATE ON forecasts
    WHEN """ + " OR ".join(f"NEW.{c} IS NOT OLD.{c}" for c in ("id", *FORECAST_FIELDS)) + """
         OR OLD.actual_w IS NOT NULL
    BEGIN SELECT RAISE(ABORT, 'forecasts are append-only: only an empty actual may be attached'); END;
"""


# --------------------------------------------------------------------------- connection
def db_path() -> Path:
    return Path(os.environ.get(DB_ENV) or DEFAULT_DB)


def _protected(path: Path) -> bool:
    p, root = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(EVALUATION))
    return p == root or p.startswith(root + os.sep)


def _open(path: Path) -> sqlite3.Connection:
    if _protected(path):
        raise PermissionError("the activity store may not live under artifacts/evaluation")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=5)
    try:                                   # an open handle locks the file on Windows: close it before moving aside
        con.row_factory = sqlite3.Row
        _migrate(con)
        con.executescript(SCHEMA)
        for table, cols in COLUMNS.items():
            have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
            if not set(cols) <= have:
                raise sqlite3.DatabaseError(f"{table} lacks columns {sorted(set(cols) - have)}")
    except BaseException:
        con.close()
        raise
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """Add columns introduced later (with their defaults) to an existing database, so a schema extension never
    reads as corruption and never wipes the history."""
    for table, cols in COLUMNS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        if not have:
            continue
        added = False
        for c, d in cols.items():
            if c not in have and "PRIMARY KEY" not in d and "NOT NULL" not in d:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {c} {d}")
                added = True
        if added and table == "forecasts":           # the append-only trigger must cover the new columns too
            con.execute("DROP TRIGGER IF EXISTS forecasts_append_only")
    # the archive key now includes model_version: a retrain's backfill is a separate set of rows, never ignored as a
    # duplicate of the superseded model's. Dropping the old index touches no row.
    con.execute("DROP INDEX IF EXISTS forecasts_one_per_pair")


def _move_aside(path: Path) -> None:
    """Preserve the original file for recovery. Stop if it cannot be renamed."""
    for p in (path, Path(f"{path}-journal")):
        if p.exists():
            p.rename(p.with_name(f"{p.name}.corrupt-{datetime.now():%Y%m%d-%H%M%S-%f}"))


@contextmanager
def connection():
    path = db_path()
    try:
        con = _open(path)
    except sqlite3.DatabaseError as exc:
        # A concurrent writer, read-only folder or full disk must never trigger recovery.
        if (getattr(exc, "sqlite_errorcode", 0) & 255) not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise
        log.warning("activity store %s unreadable (%s): recreating it empty", path, exc)
        _move_aside(path)
        con = _open(path)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _quiet(default=None):
    """History never breaks a page: a failed read or write is logged and returns ``default``."""
    def deco(fn):
        @wraps(fn)
        def inner(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as exc:  # noqa: BLE001
                log.warning("activity store: %s failed: %s", fn.__name__, exc)
                return default() if callable(default) else default
        return inner
    return deco


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _insert(con: sqlite3.Connection, table: str, row: dict) -> int:
    cols = [c for c in row if c in COLUMNS[table]]
    cur = con.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                      [row[c] for c in cols])
    return int(cur.lastrowid)


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


# --------------------------------------------------------------------------- queries
def outcome_of(answer: dict) -> Optional[str]:
    """answered | partial | abstained, or None when the answer is a technical failure (never an abstention)."""
    from src.errors import ERROR_CODES
    status, code = answer.get("status"), answer.get("abstain_code") or ""
    if status == "error" or code in ERROR_CODES:
        return None
    if status == "abstained":
        return "abstained"
    if status == "answered":
        return "partial" if answer.get("partial") else "answered"
    return None


def _evidence_refs(answer: dict) -> list[dict]:
    """Evidence by id: the per-answer label, its type and a stable reference (a passage's chunk_id)."""
    out = []
    for e in answer.get("evidence") or []:
        raw = e.get("raw") or {}
        ref = raw.get("chunk_id") if e.get("type") == "doc" else None
        out.append({"id": e.get("evidence_id"), "type": e.get("type"), "ref": ref})
    return out


def _strip_passages(out: dict) -> dict:
    """The turn without passage text (it lives in the chunk store and is re-read from it on reopen)."""
    out = copy.deepcopy(out)
    a = out.get("answer") or {}
    doc_ids = set()
    for e in a.get("evidence") or []:
        if e.get("type") == "doc":
            e["content"] = None
            doc_ids.add(e.get("evidence_id"))
    for p in (a.get("abstention") or {}).get("partial_evidence") or []:
        if p.get("type") == "doc" or p.get("evidence_id") in doc_ids:
            p["excerpt"] = None
    for att in a.get("attempts") or []:
        for v in att.get("verdicts") or []:
            v.pop("premise", None)
    return out


def _claims(answer: dict) -> tuple[int, int]:
    """Non-exempt final sentences, and those the verifier SUPPORTED."""
    s = [x for x in answer.get("final_sentences") or [] if x.get("verdict") != "EXEMPT"]
    return len(s), sum(x.get("verdict") == "SUPPORTED" for x in s)


@_quiet()
def record_turn(turn: dict, *, site_id: str, model_version: str, corpus_version: str) -> Optional[int]:
    """One Ask turn. A completed question -> ``queries``; a technical failure -> ``errors``; a question that was
    not sent (held out, not cached) -> nothing. Returns the query row id."""
    kind = turn.get("kind")
    if kind in ("llm_error", "tool_error", "failure"):
        record_error(turn.get("question", ""), kind, turn.get("error", ""), site_id=site_id)
        return None
    if kind != "ok" or not turn.get("out"):
        return None
    out = turn["out"]
    a, routing = out["answer"], out.get("routing") or {}
    outcome = outcome_of(a)
    if outcome is None:
        from src.errors import TOOL_ERROR
        record_error(turn.get("question", ""), "tool_error" if a.get("abstain_code") == TOOL_ERROR else "llm_error",
                     a.get("abstain_reason") or "", site_id=site_id)
        return None
    calls = turn.get("calls") or []
    n_claims, n_verified = _claims(a)
    trace_id = turn.setdefault("trace_id", uuid.uuid4().hex)
    stored = _strip_passages(out) | {"calls": [{k: c.get(k) for k in ("purpose", "cached", "api_attempts", "tokens_in",
                                                                       "tokens_out")} for c in calls]}
    row = {"ts": datetime.fromtimestamp(turn.get("at") or time.time()).astimezone().isoformat(timespec="seconds"),
           "site_id": site_id, "question": turn["question"], "route": routing.get("route"),
           "route_rationale": routing.get("rationale"), "outcome": outcome,
           "abstain_code": a.get("abstain_code") if outcome == "abstained" else None,
           "confidence": _num((a.get("confidence") or {}).get("score")), "n_claims": n_claims, "n_verified": n_verified,
           "evidence_ids": json.dumps(_evidence_refs(a)),
           "answer_text": a.get("text") or " ".join(s.get("text", "") for s in a.get("final_sentences") or []),
           "calls": sum(int(c.get("api_attempts") or 0) for c in calls),
           "tokens": sum(int(c.get("tokens_in") or 0) + int(c.get("tokens_out") or 0) for c in calls),
           "latency_ms": int(round(float(out.get("total_s") or 0) * 1000)), "model_version": model_version,
           "corpus_version": corpus_version, "trace_id": trace_id, "trace": json.dumps(stored, default=str)}
    with connection() as con:
        qid = _insert(con, "queries", row)
    for e in a.get("evidence") or []:                 # the agent's own model runs are logged too
        if e.get("type") == "model":
            record_prediction(e.get("raw") or {}, site_id=site_id, source_ref=e.get("source_ref"))
    return qid


@_quiet()
def record_error(question: str, kind: str, detail: str, *, site_id: Optional[str] = None) -> Optional[int]:
    with connection() as con:
        return _insert(con, "errors", {"ts": _now(), "site_id": site_id, "question": question, "kind": kind,
                                       "detail": str(detail)[:2000]})


@_quiet(list)
def recent_queries(limit: int = 50) -> list[dict]:
    with connection() as con:
        return [dict(r) for r in con.execute(
            "SELECT id, ts, site_id, question, outcome, abstain_code, confidence, n_claims, n_verified "
            "FROM queries ORDER BY id DESC LIMIT ?", (limit,))]


@_quiet(0)
def last_query_id() -> int:
    with connection() as con:
        return int(con.execute("SELECT COALESCE(MAX(id), 0) FROM queries").fetchone()[0])


@_quiet(lambda: {"asked": 0, "abstained": 0, "abstention_rate": None, "mean_confidence": None})
def session_stats(first_id: int) -> dict:
    """Counters over the questions asked since ``first_id`` (this session). Errors are not questions."""
    with connection() as con:
        r = con.execute("SELECT COUNT(*), SUM(outcome = 'abstained'), AVG(confidence) FROM queries WHERE id >= ?",
                        (first_id,)).fetchone()
    n, ab, conf = int(r[0] or 0), int(r[1] or 0), r[2]
    return {"asked": n, "abstained": ab, "abstention_rate": ab / n if n else None, "mean_confidence": conf}


@_quiet(0)
def count_errors() -> int:
    with connection() as con:
        return int(con.execute("SELECT COUNT(*) FROM errors").fetchone()[0])


def _passages(chunk_ids: Iterable[str]) -> dict[str, str]:
    ids = [c for c in chunk_ids if c]
    if not ids or not CHUNKS.exists():
        return {}
    df = pd.read_parquet(CHUNKS, columns=["chunk_id", "text"], filters=[("chunk_id", "in", ids)])
    return dict(zip(df["chunk_id"], df["text"]))


@_quiet()
def load_turn(query_id: int) -> Optional[dict]:
    """A past turn, rebuilt from the store: passages re-read from the chunk store by id. Never re-runs anything."""
    with connection() as con:
        r = con.execute("SELECT * FROM queries WHERE id = ?", (query_id,)).fetchone()
    if r is None or not r["trace"]:
        return None
    r = dict(r)
    stored = json.loads(r["trace"])
    calls = stored.pop("calls", [])
    a = stored["answer"]
    refs = {x["id"]: x.get("ref") for x in json.loads(r["evidence_ids"] or "[]")}
    text = _passages(refs.values())
    gone = (f"This passage is no longer in the chunk store; it was cited under corpus "
            f"'{r['corpus_version']}'.")
    for e in a.get("evidence") or []:
        if e.get("type") == "doc" and e.get("content") is None:
            e["content"] = text.get(refs.get(e.get("evidence_id")), gone)
    for p in (a.get("abstention") or {}).get("partial_evidence") or []:
        if p.get("excerpt") is None:
            p["excerpt"] = text.get(refs.get(p.get("evidence_id")), gone)
    return {"question": r["question"], "kind": "ok", "out": stored, "calls": calls, "error": "",
            "at": datetime.fromisoformat(r["ts"]).timestamp(), "trace_id": r["trace_id"], "from_history": True,
            "row": {k: v for k, v in r.items() if k != "trace"}}


@_quiet(0)
def clear_queries() -> int:
    """Clear the question history (and its error log). Model runs and the corpus record are kept."""
    with connection() as con:
        n = con.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
        con.execute("DELETE FROM queries")
        con.execute("DELETE FROM errors")
    return int(n)


# --------------------------------------------------------------------------- performance-model runs and forecasts
def _enum(x):
    return getattr(x, "value", x)


def prediction_row(result: Any, *, site_id: str, extra_inputs: Optional[dict] = None,
                   source_ref: Optional[str] = None, actual: Optional[float] = None,
                   actual_source: Optional[str] = None) -> dict:
    """A ``PredictionResult`` (performance model or forecast), or an agent's model evidence, as one log row.
    A hard out-of-domain result is stored with NO number, whatever the result object carried."""
    if isinstance(result, dict):
        i = result.get("inputs") or {}
        inputs = {"timestamp": i.get("timestamp"), "irradiance": i.get("irradiance"), "module_temp": i.get("module_temp"),
                  "ambient_temp": i.get("ambient_temp"), "wind_speed": i.get("wind_speed")}
        head = (source_ref or "").split(" (")[0]          # "<model> v<version> (<mode>)"
        name, _, version = head.rpartition(" v") if " v" in head else (head, "", "")
        f = {"mode": result.get("mode"), "pmax": result.get("predicted_pmax"),
             "iv": result.get("prediction_interval"), "mae": result.get("expected_mae"),
             "extrap": result.get("expected_mae_extrapolated"), "in_domain": result.get("in_domain"),
             "ood": [str(_enum(x)) for x in result.get("ood_reasons") or []], "weather": result.get("weather_source"),
             "name": result.get("model_name") or name or None, "version": result.get("model_version") or version or None,
             "horizon": result.get("horizon_minutes")}
        if actual is None and _num(result.get("observed_pmax")) is not None:
            actual, actual_source = result["observed_pmax"], "dataset (measured)"
    else:
        x = result.inputs
        ts = getattr(x, "timestamp", None)
        inputs = {"timestamp": str(ts) if ts is not None else None, "irradiance": _num(getattr(x, "gt", None)),
                  "module_temp": _num(getattr(x, "temp_mid_avg", None)), "ambient_temp": _num(getattr(x, "tamb", None)),
                  "wind_speed": _num(getattr(x, "ws", None))}
        f = {"mode": _enum(result.mode), "pmax": result.predicted_pmax, "iv": result.prediction_interval,
             "mae": result.expected_mae, "extrap": result.expected_mae_extrapolated, "in_domain": result.in_domain,
             "ood": [str(_enum(o)) for o in result.ood_reasons], "weather": _enum(result.weather_source),
             "name": result.model_name, "version": result.model_version, "horizon": result.horizon_minutes}
        if actual is None and _num(getattr(result, "observed_pmax", None)) is not None:
            actual, actual_source = result.observed_pmax, "dataset (measured)"
    ood = [o for o in f["ood"] if o and o != "none"]
    hard = bool(set(ood) & HARD)
    iv = f["iv"] or (None, None)
    if f.get("horizon"):
        inputs["horizon_minutes"] = f["horizon"]
    inputs |= extra_inputs or {}
    return {"ts": _now(), "site_id": site_id, "mode": f["mode"], "inputs": json.dumps(inputs, default=str),
            "predicted_pmax": None if hard else _num(f["pmax"]),
            "interval_low": None if hard else _num(iv[0]), "interval_high": None if hard else _num(iv[1]),
            "expected_mae": None if hard else _num(f["mae"]), "extrapolated": int(bool(f["extrap"])),
            "in_domain": int(bool(f["in_domain"])), "ood_reasons": json.dumps(ood), "weather_source": f["weather"],
            "model_name": f["name"], "model_version": f["version"], "actual_pmax": _num(actual),
            "actual_source": actual_source if _num(actual) is not None else None}


@_quiet()
def record_prediction(result: Any, *, site_id: str, extra_inputs: Optional[dict] = None,
                      source_ref: Optional[str] = None, actual: Optional[float] = None,
                      actual_source: Optional[str] = None) -> Optional[int]:
    row = prediction_row(result, site_id=site_id, extra_inputs=extra_inputs, source_ref=source_ref, actual=actual,
                         actual_source=actual_source)
    with connection() as con:
        rid = _insert(con, "predictions", row)
    cl = result.get("_cleaning") if isinstance(result, dict) else getattr(result, "cleaning", None)
    if cl and cl.get("quarantine_rows"):                      # what the inputs lost to cleaning, kept for audit
        record_quarantine([{**q, "provenance": cl.get("provenance")} for q in cl["quarantine_rows"]])
    return rid


@_quiet(0)
def record_profile(profile: pd.DataFrame, attrs: dict, *, site_id: str, extra_inputs: Optional[dict] = None) -> int:
    """A day-profile forecast: one row per hour (each can be matched to a measured hour)."""
    if profile is None or profile.empty:
        return 0
    rows = []
    for _, r in profile.iterrows():
        reasons = [x for x in str(r.get("ood_reasons") or "").split("|") if x]
        ts = r.get(CFG.TIME_COL)
        rows.append(prediction_row({
            "mode": "day_profile", "predicted_pmax": r.get("predicted_pmax"),
            "prediction_interval": (r.get("interval_low"), r.get("interval_high")),
            "expected_mae": r.get("expected_mae"), "expected_mae_extrapolated": bool(set(reasons) - HARD - {"none"}),
            "in_domain": bool(r.get("in_domain")), "ood_reasons": reasons,
            "weather_source": attrs.get("weather_source"), "model_name": attrs.get("model_name"),
            "inputs": {"timestamp": str(pd.Timestamp(ts)) if ts is not None and pd.notna(ts) else None,
                       "irradiance": _num(r.get("irradiance")), "module_temp": _num(r.get("module_temp")),
                       "ambient_temp": _num(r.get("ambient_temp")), "wind_speed": _num(r.get("wind_speed"))}},
            site_id=site_id, extra_inputs=extra_inputs))
    with connection() as con:
        for row in rows:
            _insert(con, "predictions", row)
    return len(rows)


@_quiet(pd.DataFrame)
def predictions(site_id: str, limit: int = 500) -> pd.DataFrame:
    with connection() as con:
        return pd.read_sql_query("SELECT * FROM predictions WHERE site_id = ? ORDER BY id DESC LIMIT ?", con,
                                 params=(site_id, limit))


@_quiet(0)
def count_predictions(site_id: str) -> int:
    with connection() as con:
        return int(con.execute("SELECT COUNT(*) FROM predictions WHERE site_id = ?", (site_id,)).fetchone()[0])


def is_hard(ood_json: Optional[str]) -> bool:
    try:
        return bool(set(json.loads(ood_json or "[]")) & HARD)
    except (TypeError, ValueError):
        return False


def residual(row: dict) -> Optional[float]:
    """model value - actual (positive when the plant produced less than the model). None on a rejection."""
    if is_hard(row.get("ood_reasons")):
        return None
    p, a = _num(row.get("predicted_pmax")), _num(row.get("actual_pmax"))
    return None if p is None or a is None else p - a


def materially_below(row: dict) -> bool:
    """Actual under the 90 % interval's lower bound; without an interval, short by more than twice the expected
    error. Shown, not acted on: no detection or alerting."""
    r = residual(row)
    if r is None or r <= 0:
        return False
    lo, a, mae = _num(row.get("interval_low")), _num(row.get("actual_pmax")), _num(row.get("expected_mae"))
    if lo is not None:
        return a < lo
    return mae is not None and r > 2 * mae


class ActualsError(ValueError):
    pass


def _pick(cols: list[str], *needles: str) -> Optional[str]:
    low = {c: c.lower() for c in cols}
    for n in needles:
        for c, lc in low.items():
            if n in lc:
                return c
    return None


def parse_actuals(df: pd.DataFrame) -> pd.DataFrame:
    """timestamp + measured power (+ optional site) from an uploaded table. Raises ``ActualsError`` with the cause."""
    cols = [str(c) for c in df.columns]
    df = df.set_axis(cols, axis=1)
    t = _pick(cols, "timestamp", "datetime", "time", "date")
    p = _pick(cols, "actual", "measured", "pmax", "power")
    if t is None or p is None:
        raise ActualsError(f"Need a timestamp column and a measured-power column; found {', '.join(cols) or 'none'}.")
    s = _pick(cols, "site")
    out = pd.DataFrame({"timestamp": pd.to_datetime(df[t], errors="coerce"),
                        "actual": pd.to_numeric(df[p], errors="coerce")})
    if s:
        out["site_id"] = df[s].astype(str).str.strip()
    out = out.dropna(subset=["timestamp", "actual"])
    if getattr(out["timestamp"].dt, "tz", None) is not None:
        out["timestamp"] = out["timestamp"].dt.tz_localize(None)
    if out.empty:
        raise ActualsError(f"No rows with both a readable timestamp ('{t}') and a number ('{p}').")
    return out


@_quiet(lambda: {"matched": 0, "rows": 0, "error": "the activity store could not be updated"})
def attach_actuals(df: pd.DataFrame, site_id: str, source: str) -> dict:
    """Match measured power to this site's logged forecasts and performance-model runs by target timestamp (nearest within 5 minutes) and site.
    Rows with a site column naming another site are ignored. Returns counts."""
    try:
        act = parse_actuals(df)
    except ActualsError as exc:
        return {"matched": 0, "rows": 0, "error": str(exc)}
    if "site_id" in act:
        act = act[act["site_id"] == site_id]
    act = act.sort_values("timestamp")
    with connection() as con:
        preds = [(r["id"], json.loads(r["inputs"] or "{}").get("timestamp"))
                 for r in con.execute("SELECT id, inputs FROM predictions WHERE site_id = ?", (site_id,))]
        targets = pd.DataFrame([(i, pd.to_datetime(t, errors="coerce")) for i, t in preds if t],
                               columns=["id", "timestamp"]).dropna()
        if targets.empty or act.empty:
            return {"matched": 0, "rows": len(act), "error": None}
        if getattr(targets["timestamp"].dt, "tz", None) is not None:
            targets["timestamp"] = targets["timestamp"].dt.tz_localize(None)
        m = pd.merge_asof(targets.sort_values("timestamp"), act[["timestamp", "actual"]], on="timestamp",
                          direction="nearest", tolerance=ACTUAL_TOLERANCE).dropna(subset=["actual"])
        con.executemany("UPDATE predictions SET actual_pmax = ?, actual_source = ? WHERE id = ?",
                        [(float(a), source, int(i)) for i, a in zip(m["id"], m["actual"])])
    return {"matched": len(m), "rows": len(act), "error": None}


# --------------------------------------------------------------------------- ingestions
def _family_code(f: str) -> str:
    return (f or "").strip()[:1].upper()


def corpus_snapshot() -> dict:
    """What the corpus is now: sources.csv, the files on disk, the chunk and page stores, the build's rejections."""
    meta = json.loads(CFG.KB_INDEX_META.read_text(encoding="utf-8")) if CFG.KB_INDEX_META.exists() else {}
    sources = {Path(r["filename"]).stem: r for r in csv.DictReader((KB / "sources.csv").open(encoding="utf-8-sig"))} \
        if (KB / "sources.csv").exists() else {}
    files = {p.stem: p for p in KB.glob("*/*.pdf")}
    chunks = pd.read_parquet(CHUNKS, columns=["doc_id", "title", "publisher", "year", "tier", "family"]) \
        if CHUNKS.exists() else pd.DataFrame(columns=["doc_id"])
    pages = pd.read_parquet(PAGES, columns=["doc_id"])["doc_id"].value_counts().to_dict() if PAGES.exists() else {}
    rej = json.loads(CFG.KB_REJECTED_JSON.read_text(encoding="utf-8")) if CFG.KB_REJECTED_JSON.exists() else {}
    scanned = {Path(str(r.get("file", ""))).stem: r.get("reason", "rejected as scanned") for r in
               rej.get("rejected_scanned") or []}
    problems = {Path(str(r.get("file", r.get("filename", "")))).stem: str(r.get("problem") or r.get("reason") or r)
                for r in rej.get("metadata_problems") or [] if isinstance(r, dict)}
    built = meta.get("built_at") or ""
    version = (f"{meta.get('n_docs')} docs, {meta.get('n_chunks'):,} chunks, index {built[:10]}"
               if meta.get("n_docs") else "index not built")
    n_chunks = chunks["doc_id"].value_counts().to_dict() if len(chunks) else {}
    first = chunks.drop_duplicates("doc_id").set_index("doc_id").to_dict("index") if len(chunks) else {}
    docs = []
    for d in sorted(set(sources) | set(files) | set(n_chunks)):
        s, c = sources.get(d) or {}, first.get(d) or {}
        n = int(n_chunks.get(d, 0))
        if n:
            status, reason = "indexed", None
        elif d in scanned:
            status, reason = "rejected", f"scanned PDF: {scanned[d]}"
        elif d in problems:
            status, reason = "rejected", f"metadata problem: {problems[d]}"
        elif d in sources and d not in files:
            status, reason = "rejected", "listed in sources.csv, but the file is not in data/knowledge_base"
        elif d in files and d not in sources:
            status, reason = "rejected", "file present, but it has no row in sources.csv"
        else:
            status, reason = "rejected", f"file and metadata present, but not in the index built {built[:10]}"

        def pick(k):
            v = s.get(k)
            return v if v not in (None, "") else c.get(k)

        year, tier = pick("year"), pick("tier")
        docs.append({"doc_id": d, "filename": s.get("filename") or (files[d].name if d in files else None),
                     "title": pick("title") or d, "publisher": pick("publisher"),
                     "year": int(year) if str(year or "").isdigit() else None,
                     "tier": int(tier) if str(tier or "").isdigit() else None,
                     "family": _family_code(str(pick("family") or "")) or None,
                     "pages": int(pages[d]) if d in pages else None, "chunks": n, "status": status, "reason": reason})
    return {"built_at": built, "version": version, "n_docs_meta": meta.get("n_docs"),
            "n_chunks_meta": meta.get("n_chunks"), "n_sources": len(sources), "n_files": len(files), "docs": docs}


@_quiet(0)
def sync_ingestions(snapshot: Optional[dict] = None) -> int:
    """Record the current index build once (the first call backfills the existing corpus). A later build
    supersedes the earlier rows. Idempotent: an already-recorded build adds nothing. Returns rows added."""
    snap = snapshot or corpus_snapshot()
    ts = snap["built_at"] or _now()
    with connection() as con:
        if con.execute("SELECT 1 FROM ingestions WHERE ts = ? LIMIT 1", (ts,)).fetchone():
            return 0
        con.execute("UPDATE ingestions SET status = 'superseded', reason = ? WHERE status != 'superseded'",
                    (f"superseded by the index built {ts[:16].replace('T', ' ')}",))
        for d in snap["docs"]:
            _insert(con, "ingestions", d | {"ts": ts, "corpus_version": snap["version"]})
    return len(snap["docs"])


@_quiet(pd.DataFrame)
def ingestions(include_superseded: bool = False) -> pd.DataFrame:
    with connection() as con:
        return pd.read_sql_query("SELECT * FROM ingestions" + ("" if include_superseded else
                                 " WHERE status != 'superseded'") + " ORDER BY ts DESC, status, family, year DESC", con)



# --------------------------------------------------------------------------- quarantine (the cleaning layer)
def record_quarantine(rows: list) -> int:
    """Append quarantine rows (an identical row already recorded is skipped). Never deletes. Raises on failure."""
    if not rows:
        return 0
    cols = ["source_table", "timestamp_utc", "site_id", "reason", "rule_version", "excluded_at", "values_json",
            "provenance"]
    with connection() as con:
        before = con.total_changes
        con.executemany(f"INSERT OR IGNORE INTO quarantine ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                        [[r.get(c) if c != "excluded_at" else (r.get(c) or _now()) for c in cols] for r in rows])
        return con.total_changes - before


def backfill_record_quarantine(site_id: str) -> int:
    """A site's own record's flagged rows (the cleaner flags in place, never deletes) as quarantine rows."""
    from src.registry import site_metadata
    from src.site_data import load_site_clean
    df = load_site_clean(site_id)
    bad = df[df["quality_flag"] != ""]
    off = pd.Timedelta(hours=site_metadata(site_id)["utc_offset_hours"])
    vals = [c for c in ("power", "irradiance", "module_temp", "ambient_temp", "wind_speed", "ratio") if c in bad]
    rows = [{"source_table": f"clean_dataset ({site_id})",
             "timestamp_utc": utc_iso_q(pd.Timestamp(r[CFG.TIME_COL]) - off), "site_id": site_id,
             "reason": r["quality_flag"], "rule_version": "record_2010 (src/cleaning/record.py)",
             "values_json": json.dumps({k: (None if pd.isna(r[k]) else float(r[k])) for k in vals}),
             "provenance": r.get("provenance", "MEASURED")} for _, r in bad.iterrows()]
    return record_quarantine(rows)


def utc_iso_q(ts) -> str:
    return utc_iso(ts)


# --------------------------------------------------------------------------- forecast archive (live sites)
def utc_iso(ts) -> str:
    """A timestamp as the archive stores it: UTC, ISO 8601 with a Z suffix (naive input is taken as UTC)."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@_quiet(list)
def quarantine_counts() -> list:
    with connection() as con:
        return [dict(r) for r in con.execute(
            "SELECT source_table, reason, rule_version, COUNT(*) AS n FROM quarantine GROUP BY source_table, reason, "
            "rule_version ORDER BY source_table, n DESC")]


@_quiet(dict)
def provenance_counts() -> dict:
    out = {}
    with connection() as con:
        for t in ("predictions", "queries", "quarantine"):
            out[t] = {str(r[0]): int(r[1]) for r in con.execute(
                f"SELECT provenance, COUNT(*) FROM {t} GROUP BY provenance")}
    return out


def forecast_row(*, mode: str, site_id: str, issue_time, target_time, model_name: str, site_state: str,
                 weather_tier: str, **kw) -> dict:
    """One archive row. ``horizon_min`` is DERIVED from the timestamps; passing it is an error."""
    if "horizon_min" in kw:
        raise ValueError("horizon_min is derived from issue_time and target_time, never supplied")
    i, t = utc_iso(issue_time), utc_iso(target_time)
    h = int(round((pd.Timestamp(t) - pd.Timestamp(i)).total_seconds() / 60))
    unknown = set(kw) - set(FORECAST_FIELDS)
    if unknown:
        raise ValueError(f"not forecast fields: {sorted(unknown)}")
    return {"mode": mode, "site_id": site_id, "issue_time_utc": i, "target_time_utc": t, "horizon_min": h,
            "model_name": model_name, "site_state": site_state, "weather_tier": str(weather_tier),
            **{k: (_num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in kw.items()}}


def append_forecasts(rows: list[dict]) -> int:
    """Append rows; a row whose (mode, site, issue, target, model, model_version, tier) already exists is skipped
    (idempotent). Rows of another model version are new rows: history is never rewritten.
    Returns the number actually inserted. Raises on any schema or append-only violation."""
    if not rows:
        return 0
    cols = list(FORECAST_FIELDS)
    with connection() as con:
        before = con.total_changes
        con.executemany(f"INSERT OR IGNORE INTO forecasts ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                        [[r.get(c) for c in cols] for r in rows])
        return con.total_changes - before


def attach_forecast_actuals(mode: str, site_id: str, actuals: dict, source: str) -> int:
    """Fill ``actual_w`` for every row of (mode, site) whose target time has a measured value and no actual yet.
    ``actuals``: {target_time_utc ISO: watts}. Attaching an actual is not an update to the forecast."""
    if not actuals:
        return 0
    at = utc_iso(pd.Timestamp.now(tz="UTC"))
    with connection() as con:
        before = con.total_changes
        con.executemany("UPDATE forecasts SET actual_w = ?, actual_source = ?, actual_attached_at = ? "
                        "WHERE mode = ? AND site_id = ? AND target_time_utc = ? AND actual_w IS NULL",
                        [(float(v), source, at, mode, site_id, k) for k, v in actuals.items()])
        return con.total_changes - before


@_quiet(pd.DataFrame)
def forecasts(site_id: str, mode: str, horizon_min: Optional[int] = None, *, latest=False) -> pd.DataFrame:
    q, p = "SELECT * FROM forecasts WHERE site_id = ? AND mode = ?", [site_id, mode]
    if horizon_min is not None:
        q, p = q + " AND horizon_min = ?", p + [int(horizon_min)]
    if latest:
        # The existing version index starts with mode, site_id and issue_time_utc.
        q += " AND issue_time_utc = (" + q.replace("SELECT *", "SELECT MAX(issue_time_utc)") + ")"
        p = p + p
    with connection() as con:
        df = pd.read_sql_query(q + " ORDER BY target_time_utc, issue_time_utc", con, params=p)
    for c in ("issue_time_utc", "target_time_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


@_quiet(list)
def forecast_counts() -> list[dict]:
    with connection() as con:
        return [dict(r) for r in con.execute(
            "SELECT mode, site_id, weather_tier, horizon_min, COUNT(*) AS n, SUM(actual_w IS NOT NULL) AS with_actual "
            "FROM forecasts GROUP BY mode, site_id, weather_tier, horizon_min ORDER BY mode, site_id, horizon_min")]


# --------------------------------------------------------------------------- events (recorded by a person)
EVENT_KINDS = ("maintenance", "cleaning", "outage", "replacement", "curtailment", "other")


def record_event(site_id: str, start, end, kind: str, note: str, recorded_by: str,
                 corrects: Optional[int] = None) -> int:
    """Append one event. Never created from a residual: only a person records one (``recorded_by`` is required).
    A correction is a new row naming the row it corrects; ``kind='withdrawn'`` withdraws it."""
    if kind not in EVENT_KINDS + ("withdrawn",):
        raise ValueError(f"kind must be one of {EVENT_KINDS} (or 'withdrawn' for a correction)")
    if not str(recorded_by or "").strip():
        raise ValueError("an event names who recorded it")
    s_, e_ = utc_iso(start), utc_iso(end)
    if pd.Timestamp(e_) < pd.Timestamp(s_):
        raise ValueError("an event ends after it starts")
    with connection() as con:
        cur = con.execute("INSERT INTO events (site_id, start_utc, end_utc, kind, note, recorded_by, recorded_at, "
                          "corrects) VALUES (?,?,?,?,?,?,?,?)",
                          (site_id, s_, e_, kind, note, recorded_by.strip(), utc_iso(pd.Timestamp.now(tz="UTC")),
                           corrects))
        return int(cur.lastrowid)


def events(site_id: str, start=None, end=None, effective: bool = True) -> pd.DataFrame:
    """Events of a site overlapping [start, end]. ``effective``: the latest row of each correction chain, without
    withdrawn ones; otherwise every row ever recorded (the history)."""
    with connection() as con:
        df = pd.read_sql_query("SELECT * FROM events WHERE site_id = ? ORDER BY id", con, params=[site_id])
    if df.empty:
        return df
    if effective:
        root = {}
        for r in df.itertuples():
            root[r.id] = root.get(r.corrects, r.corrects) if pd.notna(r.corrects) else r.id
        df["chain"] = df["id"].map(root)
        df = df.sort_values("id").groupby("chain").tail(1)
        df = df[df["kind"] != "withdrawn"].drop(columns="chain")
    for c in ("start_utc", "end_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    if start is not None:
        df = df[df["end_utc"] >= pd.Timestamp(utc_iso(start))]
    if end is not None:
        df = df[df["start_utc"] <= pd.Timestamp(utc_iso(end))]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- replay runs
def record_replay_run(row: dict) -> None:
    cols = [c for c in COLUMNS["replay_runs"] if c != "id"]
    with connection() as con:
        con.execute(f"INSERT INTO replay_runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [row.get(c) for c in cols])


@_quiet(pd.DataFrame)
def replay_runs(site_id: Optional[str] = None) -> pd.DataFrame:
    q, p = "SELECT * FROM replay_runs", []
    if site_id:
        q, p = q + " WHERE site_id = ?", [site_id]
    with connection() as con:
        return pd.read_sql_query(q + " ORDER BY id", con, params=p)
