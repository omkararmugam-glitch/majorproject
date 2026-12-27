"""Read-only data tools: the Copilot's only access to the app's own sites, forecasts, data quality and validation.

Each function returns a JSON-serialisable dict and never raises:
  ok        True, or False with ``error`` (a code) and ``message``
  source    the store, table or file the numbers came from
  caveats   what the numbers do and do not mean (site state, tier, provenance of location and timezone, ...)
  context   site id and name, state (UNVALIDATED / ACCUMULATING / VALIDATED), capability tier, and where location
            and timezone came from (read from file / inferred / entered)

Nothing here computes a new statistic the app does not already compute. The numbers come from the same functions the
Reports and the Forecast page use (``reports.context``, ``src.expectation``, ``src.ingestion.validation``) and are only
reshaped: units are converted for display (W -> kW, fraction -> %), and rounded. A value the app has not measured is
returned as ``{"measured": false, "reason": ...}`` with the app's own reason, never estimated.

READ-ONLY: no function writes, deletes, uploads, trains or changes a setting (tests/test_copilot_tools.py checks
that no file under artifacts/ or data/ changes while every tool runs).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

SITE_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,79}$")
RESOLUTIONS = ("native", "hour", "day")
MAX_DAYS = {"native": 7, "hour": 31, "day": 366}  # range caps per resolution (larger requests are refused)
MAX_ROWS = 200  # rows returned per table; totals cover the whole period
NOT_MEASURED = "not measured"


# --------------------------------------------------------------------------- helpers
def _err(code: str, message: str, source: str = "argument validation", **extra) -> dict:
    return {"ok": False, "error": code, "message": message, "source": source, "caveats": [], **extra}


def _num(cell: Any) -> Any:
    """A report table cell as a number when it is one ("1,344" -> 1344, "7.18 %" -> 7.18); otherwise unchanged."""
    if isinstance(cell, (int, float)) and not isinstance(cell, bool):
        return None if isinstance(cell, float) and not np.isfinite(cell) else cell
    s = str(cell).strip()
    m = re.fullmatch(r"(-?[\d,]*\.?\d+)\s*(%|W|m|°|days?)?", s)
    if not m:
        return s
    v = float(m.group(1).replace(",", ""))
    return int(v) if v.is_integer() and "." not in m.group(1) else v


def _table(block: dict) -> list[dict]:
    return [{c: _num(v) for c, v in zip(block["columns"], row, strict=False)} for row in block["rows"]]


def _r(x: Any, nd: int = 3) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if np.isfinite(f) else None


def known_sites() -> list[str]:
    from src.registry import list_sites as _ls

    return list(_ls())


def _site(site_id: Any) -> tuple[str | None, dict | None]:
    """(site_id, None) when valid and registered; (None, error dict) otherwise. The id is checked against a strict
    pattern BEFORE any lookup, so a path ("../.env") or SQL text never reaches the registry or a query."""
    if not isinstance(site_id, str) or not site_id.strip():
        return None, _err(
            "missing_site", "site_id is required: name one of the registered sites", known_sites=known_sites()
        )
    sid = site_id.strip()
    if not SITE_RX.match(sid):
        return None, _err(
            "invalid_site_id", "site_id may contain only letters, digits, '_' and '-'", known_sites=known_sites()
        )
    sites = known_sites()
    if sid not in sites:
        return None, _err("unknown_site", f"no registered site is called {sid!r}", known_sites=sites)
    return sid, None


def _meta(site_id: str) -> dict:
    from reports.context import _meta as m

    return m(site_id)


def context(site_id: str) -> dict:
    """Site, state, tier, and where location and timezone came from (the Reports' settings table)."""
    import reports._util as U
    from reports.context import setting_rows, state_and_tier

    meta = _meta(site_id)
    st = state_and_tier(site_id, meta)
    rows = {r["setting"]: r for r in setting_rows(site_id, U.current_run(site_id, meta), meta)}
    lat, tz = rows.get("Latitude") or {}, rows.get("Timezone") or {}
    return {
        "site_id": site_id,
        "site_name": meta.get("name") or site_id,
        "state": st["state"],
        "state_reason": st.get("state_reason") or "",
        "tier": st.get("tier"),
        "tier_label": st.get("tier_label"),
        "location": {
            "latitude": _num(str(lat.get("value", "")).replace("°", "").strip()),
            "longitude": _num(str((rows.get("Longitude") or {}).get("value", "")).replace("°", "").strip()),
            "provenance": lat.get("provenance", "not recorded"),
        },
        "timezone": {"value": tz.get("value", "not recorded"), "provenance": tz.get("provenance", "not recorded")},
        "rated_capacity_w": _r(meta.get("rated_capacity_w"), 1),
    }


def _base_caveats(ctx: dict) -> list[str]:
    out = []
    if ctx["state"] != "VALIDATED":
        out.append(f"Site state {ctx['state']}: no figure is a validated expected error ({ctx['state_reason']}).")
    out.append(
        f"Location {ctx['location']['provenance']}; timezone {ctx['timezone']['value']} "
        f"({ctx['timezone']['provenance']})."
    )
    return out


def _parse_time(v: Any, name: str) -> tuple[pd.Timestamp | None, dict | None]:
    if v is None or v == "":
        return None, None
    if not isinstance(v, str) or len(v) > 40 or not re.fullmatch(r"[0-9T:\-+ .Z]+", v):
        return None, _err("invalid_date", f"{name} must be an ISO date or date-time such as 2025-11-30")
    try:
        t = pd.Timestamp(v)
    except (ValueError, TypeError):
        return None, _err("invalid_date", f"{name} {v!r} is not a date")
    if t.tzinfo is not None:  # the record's clock is site local: drop an explicit offset
        t = t.tz_localize(None)
    return t, None


def _period(rep_local: pd.Series, start: Any, end: Any, cap_days: int) -> tuple[tuple | None, dict | None]:
    """[start, end) in site-local time; default = the last day of the record (the Forecast page's default)."""
    s, e1 = _parse_time(start, "start")
    if e1:
        return None, e1
    e, e2 = _parse_time(end, "end")
    if e2:
        return None, e2
    if s is None and e is None:
        s = pd.Timestamp(rep_local.max()).normalize()
        e = s + pd.Timedelta(days=1)
    elif s is None or e is None:
        one = s if s is not None else e
        s = one.normalize()
        e = s + pd.Timedelta(days=1)
    if e <= s:
        return None, _err("invalid_period", "end must be after start")
    if (e - s) > pd.Timedelta(days=cap_days):
        return None, _err("period_too_long", f"at most {cap_days} days per request at this resolution")
    return (s, e), None


def _record_span(rep: pd.DataFrame) -> dict:
    return {"first": str(pd.Timestamp(rep["local"].min())), "last": str(pd.Timestamp(rep["local"].max()))}


def _replay(site_id: str) -> tuple[pd.DataFrame | None, dict | None]:
    from reports.context import stored_replay

    try:
        rep = stored_replay(site_id)
    except Exception as exc:  # noqa: BLE001  (a site without a model version or replay store)
        return None, _err(
            "not_computed",
            f"no stored replay for this site ({type(exc).__name__})",
            source="src.expectation replay store",
        )
    if rep is None or rep.empty:
        return None, _err(
            "not_computed",
            "the replay has not been computed for this site yet (the Forecast page "
            "computes it when it opens in Replay mode)",
            source="src.expectation replay store",
        )
    rep = rep.copy()
    rep["local"] = pd.to_datetime(rep["local"])
    return rep, None


def _iso(ts: pd.Series, off: float | None) -> list[str]:
    from reports.exports import _iso as iso

    return list(iso(ts, off))


# --------------------------------------------------------------------------- 1. list_sites
def list_sites() -> dict:
    """Every registered site with its state and capability tier."""
    out = []
    for sid in known_sites():
        try:
            c = context(sid)
            out.append({k: c[k] for k in ("site_id", "site_name", "state", "tier")})
        except Exception as exc:  # noqa: BLE001  (one broken site record must not hide the others)
            out.append({"site_id": sid, "error": type(exc).__name__})
    return {
        "ok": True,
        "tool": "list_sites",
        "source": "site registry (artifacts/sites/<site_id>/site.json)",
        "sites": out,
        "n_sites": len(out),
        "caveats": ["A site's state and tier are read from its registry record; nothing is recomputed."],
    }


# --------------------------------------------------------------------------- 2. get_site_status
def get_site_status(site_id: str) -> dict:
    """State, tier, settings with provenance, the reason for the state, what the site may claim, and refusals."""
    sid, err = _site(site_id)
    if err:
        return {**err, "tool": "get_site_status"}
    from reports.context import build_context

    ctx_r = build_context("sites", sid)
    sec = {s["title"]: s["blocks"] for s in ctx_r["sections"]}
    claims, refusals, refusal_notes = [], [], []
    for b in sec.get("What this site can and cannot claim", []):
        if b.get("type") == "table":
            claims += _table(b)
        elif b.get("type") == "notice":
            refusal_notes.append(b["text"])
    for b in sec.get("Refusals and quarantine summary", []):
        if b.get("type") == "table":
            refusals += _table(b)
        elif b.get("type") in ("notice", "text"):
            refusal_notes.append(b["text"])
    c = context(sid)
    return {
        "ok": True,
        "tool": "get_site_status",
        "context": c,
        "source": "site registry record (site.json) through reports.context (the Site status report)",
        "state": c["state"],
        "state_reason": c["state_reason"],
        "tier": c["tier"],
        "tier_label": c["tier_label"],
        "tier_why": ctx_r["state"].get("tier_why") or "",
        "next_tier": ctx_r["state"].get("next_tier"),
        "settings": [
            {
                "setting": r["setting"],
                "value": _num(str(r["value"]).replace("°", "").strip()),
                "provenance": r["provenance"],
                "how": r["how"],
            }
            for r in ctx_r["settings"]
        ],
        "capabilities": claims,
        "quarantine_and_exclusions": refusals,
        "refusal_notes": refusal_notes,
        "caveats": _base_caveats(c) + list(ctx_r["cover"].get("caveats") or [])[:6],
    }


# --------------------------------------------------------------------------- 3. get_forecast
def get_forecast(
    site_id: str, start: str | None = None, end: str | None = None, resolution: str = "native", mode: str = "replay"
) -> dict:
    """Predicted power/energy with the app's 90 % interval for a period, timestamps site local with offset.

    mode "replay": the stored replay (the site's model on the conditions measured at each step: tier-1 weather).
    mode "live":   forecasts archived in the activity store when the Forecast page drew a live forecast."""
    sid, err = _site(site_id)
    if err:
        return {**err, "tool": "get_forecast"}
    if resolution not in RESOLUTIONS:
        return {**_err("invalid_resolution", f"resolution must be one of {list(RESOLUTIONS)}"), "tool": "get_forecast"}
    if mode not in ("replay", "live", "auto"):
        return {**_err("invalid_mode", "mode must be 'replay', 'live' or 'auto'"), "tool": "get_forecast"}
    from src.config import CFG

    pct = int(round(100 * (1 - CFG.CONFORMAL_ALPHA)))
    c = context(sid)
    off = _meta(sid).get("utc_offset_hours")
    selection_note = None
    if mode in ("live", "auto"):
        live = _live_forecast(sid, c, off, start, end, resolution, pct)
        missing = (live.get("forecast") or {}).get("measured") is False
        if mode == "live" or not missing:
            return live
        selection_note = (
            "No live forecast is archived for this site. The available prediction below is a historical "
            "replay using measured weather, not a future-weather forecast."
        )
    rep, err = _replay(sid)
    if err:
        return {**err, "tool": "get_forecast", "context": c}
    per, err = _period(rep["local"], start, end, MAX_DAYS[resolution])
    if err:
        return {**err, "tool": "get_forecast", "context": c, "record_span": _record_span(rep)}
    s, e = per
    w = rep[(rep["local"] >= s) & (rep["local"] < e)].sort_values("local")
    base = {
        "ok": True,
        "tool": "get_forecast",
        "context": c,
        "mode": "replay",
        "accuracy_scope": TIER3_NOT_MEASURED["reason"],
        "resolution": resolution,
        "period": {"start": _iso(pd.Series([s]), off)[0], "end": _iso(pd.Series([e]), off)[0], "end_exclusive": True},
        "interval_level_pct": pct,
        "source": "stored replay (src.expectation replay store; the Forecast page's Replay mode)",
        "model_version": sorted(w["model_version"].astype(str).unique().tolist()) if len(w) else [],
        "caveats": _base_caveats(c)
        + [
            "Replay: the site's model run on the weather MEASURED at each step (tier 1); it is not a forecast "
            "of future weather.",
            "Steps outside the model's validity domain have no prediction; they are not filled.",
        ],
    }
    if selection_note:
        base["selection_note"] = selection_note
        base["caveats"].append(selection_note)
    if w.empty:
        return {
            **base,
            "ok": False,
            "error": "no_data_in_period",
            "record_span": _record_span(rep),
            "message": "the record has no rows in this period",
        }
    energy = (w["expected_w"] * w["step_h"]).sum(min_count=1) / 1000.0
    base["totals"] = {
        "n_steps": int(len(w)),
        "n_predicted": int(w["expected_w"].notna().sum()),
        "predicted_energy_kwh": _r(energy, 3),
    }
    if resolution == "native":
        rows = [
            {
                "timestamp": t,
                "predicted_kw": _r(p / 1000.0, 4),
                f"lower_{pct}_kw": _r(lo / 1000.0, 4),
                f"upper_{pct}_kw": _r(hi / 1000.0, 4),
            }
            for t, p, lo, hi in zip(_iso(w["local"], off), w["expected_w"], w["low_w"], w["high_w"], strict=True)
        ]
        if w["low_w"].isna().all():
            base["caveats"].append(
                f"No {pct} % interval in this period (the app gives none here: A7 / outside the calibrated domain)."
            )
    elif resolution == "hour":
        g = w.assign(hour=w["local"].dt.floor("h"), wh=w["expected_w"] * w["step_h"]).groupby("hour")
        h = pd.DataFrame({"kw": g["expected_w"].mean() / 1000.0, "kwh": g["wh"].sum(min_count=1) / 1000.0})
        rows = [
            {"timestamp": t, "mean_predicted_kw": _r(k, 4), "predicted_kwh": _r(e_, 4)}
            for t, k, e_ in zip(_iso(pd.Series(h.index), off), h["kw"], h["kwh"], strict=True)
        ]
        base["caveats"].append(
            f"Hourly rows carry no interval: the app calibrates its {pct} % interval per step "
            "and per day/week, not per hour."
        )
    else:
        from src import expectation as E

        agg = E.aggregate(sid, "day", CFG.CONFORMAL_ALPHA, rep=rep)["rows"]
        agg = agg[(pd.to_datetime(agg["period"]) >= s.normalize()) & (pd.to_datetime(agg["period"]) < e)]
        rows = [
            {
                "date": str(pd.Timestamp(r["period"]).date()),
                "predicted_kwh": _r(r["predicted_wh"] / 1000.0, 3),
                f"lower_{pct}_kwh": _r(r["interval_low_wh"] / 1000.0, 3),
                f"upper_{pct}_kwh": _r(r["interval_high_wh"] / 1000.0, 3),
            }
            for _, r in agg.iterrows()
        ]
        base["source"] += "; day totals and intervals from src.expectation.aggregate"
    base["rows"], base["rows_returned"], base["rows_total"] = rows[:MAX_ROWS], min(len(rows), MAX_ROWS), len(rows)
    return base


def _live_forecast(sid: str, c: dict, off: float | None, start, end, resolution: str, pct: int) -> dict:
    from reports.context import _history

    saved = _issued_day_forecast(sid, c, off, start, end, resolution, pct)
    if saved is not None:
        return saved
    fc, _, _ = _history(sid, limit=20000)
    src_ = "activity store, table forecasts (archived when the Forecast page draws a live forecast)"
    if fc is None or fc.empty:
        return {
            "ok": True,
            "tool": "get_forecast",
            "context": c,
            "mode": "live",
            "source": src_,
            "forecast": {"measured": False, "reason": "no live forecast has been archived for this site"},
            "caveats": _base_caveats(c),
        }
    fc = fc[fc["mode"].astype(str).str.lower().str.contains("live")].copy()
    t = pd.to_datetime(fc["target_time_utc"], utc=True, errors="coerce")
    fc["local"] = (t + pd.Timedelta(hours=off or 0)).dt.tz_localize(None)
    if fc.empty:
        return {
            "ok": True,
            "tool": "get_forecast",
            "context": c,
            "mode": "live",
            "source": src_,
            "forecast": {"measured": False, "reason": "no live forecast has been archived for this site"},
            "caveats": _base_caveats(c),
        }
    per, err = _period(fc["local"], start, end, MAX_DAYS[resolution])
    if err:
        return {**err, "tool": "get_forecast", "context": c}
    s, e = per
    w = fc[(fc["local"] >= s) & (fc["local"] < e)].sort_values("local")
    rows = [
        {
            "timestamp": ts,
            "predicted_kw": _r(p / 1000.0, 4),
            f"lower_{pct}_kw": _r(lo / 1000.0, 4),
            f"upper_{pct}_kw": _r(hi / 1000.0, 4),
            "issued_utc": str(iss),
            "model_version": str(mv),
        }
        for ts, p, lo, hi, iss, mv in zip(
            _iso(w["local"], off),
            w["predicted_w"],
            w["interval_low"],
            w["interval_high"],
            w["issue_time_utc"],
            w["model_version"],
            strict=True,
        )
    ]
    return {
        "ok": True,
        "tool": "get_forecast",
        "context": c,
        "mode": "live",
        "resolution": "native",
        "period": {"start": _iso(pd.Series([s]), off)[0], "end": _iso(pd.Series([e]), off)[0], "end_exclusive": True},
        "interval_level_pct": pct,
        "source": src_,
        "rows": rows[:MAX_ROWS],
        "rows_returned": min(len(rows), MAX_ROWS),
        "rows_total": len(rows),
        "caveats": _base_caveats(c)
        + ["Live: forecast weather (tier 3); its error is not measured until actuals are attached."],
    }


def _issued_day_forecast(sid, ctx, off, start, end, resolution, pct):
    """The current Forecast page persists here; legacy forecasts is a separate table."""
    import sqlite3
    from app.components.activity import db_path
    path = db_path()
    if not path.exists():
        return None
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='issued_values'").fetchone():
            return None
        frame = pd.read_sql_query(
            "SELECT issued,target,value,status,version,source FROM issued_values "
            "WHERE site=? AND product='Day ahead' AND unit='W' ORDER BY issued DESC,target", con, params=(sid,))
    if frame.empty:
        return None
    frame["local"] = (pd.to_datetime(frame.target, utc=True) + pd.Timedelta(hours=off or 0)).dt.tz_localize(None)
    # Explicit periods select the most recent issue containing that period; no
    # dates means the latest whole issue. Never sum overlapping forecast runs.
    if start is not None or end is not None:
        per, err = _period(frame.local, start, end, MAX_DAYS[resolution])
        if err:
            return {**err, "tool": "get_forecast", "context": ctx}
        s, e = per
        frame = frame.loc[(frame.local >= s) & (frame.local < e)]
        if frame.empty:
            return _err("no_data_in_period", "no archived day-ahead forecast covers this period",
                        tool="get_forecast", context=ctx)
    frame = frame.loc[frame.issued.eq(frame.issued.max())].sort_values("local").copy()
    version = max(frame.version.unique(), key=lambda v: tuple(int(n) for n in re.findall(r"\d+", str(v))))
    frame = frame.loc[frame.version.eq(version)].copy()
    frame["value"] = pd.to_numeric(frame.value, errors="coerce")
    cadence = frame.local.diff().dropna().median()
    # Day-ahead uploads use quarter-hour samples; infer regular steps when present.
    step_h = cadence.total_seconds() / 3600 if pd.notna(cadence) else .25
    if start is None and end is None:
        s, e = frame.local.min(), frame.local.max() + pd.Timedelta(hours=step_h)
    frame["kwh"] = frame.value * step_h / 1000
    rows = [{"timestamp": t, "predicted_kw": _r(v / 1000, 4), "status": status,
             "issued_utc": issue, "model_version": version}
            for t, v, status, issue, version in zip(_iso(frame.local, off), frame.value,
                                                   frame.status, frame.issued, frame.version, strict=True)]
    if resolution in ("hour", "day"):
        frame["bucket"] = frame.local.dt.floor("h" if resolution == "hour" else "D")
        grouped = frame.groupby("bucket").agg(kwh=("kwh", lambda x: x.sum(min_count=1)), kw=("value", "mean"))
        rows = [{("timestamp" if resolution == "hour" else "date"): ts,
                 "predicted_kwh": _r(r.kwh), "mean_predicted_kw": _r(r.kw / 1000, 4)}
                for ts, r in zip(_iso(pd.Series(grouped.index), off), grouped.itertuples(), strict=True)]
    return {"ok": True, "tool": "get_forecast", "context": ctx, "mode": "live", "resolution": resolution,
            "accuracy_scope": TIER3_NOT_MEASURED["reason"],
            "period": {"start": _iso(pd.Series([s]), off)[0], "end": _iso(pd.Series([e]), off)[0], "end_exclusive": True},
            "issued_utc": frame.issued.iloc[0], "model_version": sorted(frame.version.unique().tolist()),
            "interval_level_pct": pct, "interval_available": False,
            "source": "activity.db issued_values: immutable Day ahead issue saved by the Forecast page",
            "totals": {"n_steps": len(frame), "n_predicted": int(frame.value.notna().sum()),
                       "predicted_energy_kwh": _r(frame.kwh.sum(min_count=1)),
                       "night_steps": int(frame.status.eq("night").sum()),
                       "night_zero_steps": int((frame.status.eq("night") & frame.value.eq(0)).sum()),
                       "daylight_zero_steps": int((frame.status.ne("night") & frame.value.eq(0)).sum()),
                       "missing_steps": int(frame.value.isna().sum())},
            "rows": rows[:MAX_ROWS], "rows_returned": min(len(rows), MAX_ROWS), "rows_total": len(rows),
            "caveats": _base_caveats(ctx) + [
                "Saved day-ahead forecast using forecast weather, not measured-weather replay; future accuracy is unmeasured.",
                "This issue retains power but not interval bounds; no bounds are reconstructed.",
                "Archived issue and model version are stated; a newly generated forecast may differ."]}


# --------------------------------------------------------------------------- 4. get_quality_summary
def get_quality_summary(site_id: str) -> dict:
    """Repairs by type, quarantine by reason with % of rows, gaps, QC flags and the accepted/refused verdict."""
    sid, err = _site(site_id)
    if err:
        return {**err, "tool": "get_quality_summary"}
    from reports.context import build_context

    r = build_context("data", sid)
    c = context(sid)
    sec = {s["title"]: s["blocks"] for s in r["sections"]}
    qc_title = next((t for t in sec if t.startswith("Quality-control")), None)

    def tables(title: str) -> list[list[dict]]:
        return [_table(b) for b in sec.get(title, []) if b.get("type") == "table"]

    def texts(title: str) -> list[str]:
        return [b["text"] for b in sec.get(title, []) if b.get("type") in ("text", "notice")]

    d = r.get("data") or {}
    verdict = r["cover"].get("verdict")
    out = {
        "ok": True,
        "tool": "get_quality_summary",
        "context": c,
        "source": "ingestion run record (cleaning report, repair ladder, quarantine file) through reports.context "
        "(the Data quality & cleaning report)",
        "verdict": verdict,
        "rows_in": d.get("rows_in"),
        "rows_trainable": d.get("rows_trainable"),
        "caveats": _base_caveats(c),
    }
    if d.get("rows_in") is None:
        out["measured"] = False
        out["reason"] = verdict
        return out
    rep_t = tables("Repairs applied")
    gap_t = tables("Gaps and missing data")
    out.update(
        {
            "repairs": {
                "summary": texts("Repairs applied"),
                "by_type": rep_t[0] if rep_t else [],
                "structural": rep_t[1] if len(rep_t) > 1 else [],
            },
            "quarantine": {"by_reason": (tables("Quarantine") or [[]])[0], "notes": texts("Quarantine")},
            "gaps": {
                "summary": texts("Gaps and missing data"),
                "missing_day_runs": gap_t[0] if gap_t else [],
                "within_day_gaps": gap_t[1] if len(gap_t) > 1 else [],
            },
            "qc_checks": (tables(qc_title) or [[]])[0] if qc_title else [],
            "not_repaired": texts("What was not repaired, and why"),
        }
    )
    out["quarantine"]["by_reason"] = [
        {**row, "pct_of_rows": row.pop("% of rows in the file", None)} for row in out["quarantine"]["by_reason"]
    ]
    return out


# --------------------------------------------------------------------------- 5. compare_actual_vs_predicted
def compare_actual_vs_predicted(site_id: str, start: str | None = None, end: str | None = None) -> dict:
    """Error of the replay against measured power in a period, with baselines, ONLY where actuals exist."""
    sid, err = _site(site_id)
    if err:
        return {**err, "tool": "compare_actual_vs_predicted"}
    c = context(sid)
    rep, err = _replay(sid)
    if err:
        return {
            "ok": True,
            "tool": "compare_actual_vs_predicted",
            "context": c,
            "measured": False,
            "reason": err["message"],
            "source": err["source"],
            "caveats": _base_caveats(c),
        }
    per, err = _period(rep["local"], start, end, 31)
    if err:
        return {**err, "tool": "compare_actual_vs_predicted", "context": c, "record_span": _record_span(rep)}
    s, e = per
    off = _meta(sid).get("utc_offset_hours")
    w = rep[(rep["local"] >= s) & (rep["local"] < e)]
    period = {"start": _iso(pd.Series([s]), off)[0], "end": _iso(pd.Series([e]), off)[0], "end_exclusive": True}
    src_ = (
        "stored replay (src.expectation) against the site's measured power; metrics as the Forecast report "
        "(reports.context._metrics); baselines from src.ingestion.validation.compare over the same period"
    )
    paired = w.dropna(subset=["expected_w", "actual_w"])
    if paired.empty:
        why = (
            "no measured power in this period"
            if w["actual_w"].notna().sum() == 0 and len(w)
            else "no row in this period has both a prediction and a measurement"
            if len(w)
            else "the record has no rows in this period"
        )
        if c["state"] == "UNVALIDATED":
            why = "the site has no measured power attached (UNVALIDATED)"
        return {
            "ok": True,
            "tool": "compare_actual_vs_predicted",
            "context": c,
            "period": period,
            "measured": False,
            "reason": why,
            "source": src_,
            "record_span": _record_span(rep),
            "caveats": _base_caveats(c),
        }
    from reports.context import _metrics

    cap = c["rated_capacity_w"]
    m = _metrics(paired.rename(columns={"expected_w": "predicted", "actual_w": "actual"}), cap)
    model = {
        "n": m["n"],
        "mae_w": _r(m["mae_w"]),
        "rmse_w": _r(m["rmse_w"]),
        "bias_w": _r(m["bias_w"]),
        "mae_kw": _r(m["mae_w"] / 1000.0, 4),
        "rmse_kw": _r(m["rmse_w"] / 1000.0, 4),
        "bias_kw": _r(m["bias_w"] / 1000.0, 4),
        "nmae_pct_of_capacity": _r(100 * m["nmae"], 2) if m["nmae"] is not None else None,
    }
    if model["nmae_pct_of_capacity"] is None:
        model["nmae_pct_of_capacity"] = {"measured": False, "reason": "no recorded capacity"}
    baselines = _baselines(sid, w)
    return {
        "ok": True,
        "tool": "compare_actual_vs_predicted",
        "context": c,
        "period": period,
        "measured": True,
        "model": model,
        "baselines": baselines,
        "tier3_forecast_error": TIER3_NOT_MEASURED,
        "source": src_,
        "caveats": _base_caveats(c)
        + [
            "Replay error on measured weather (tier 1); it is not the error of a weather-forecast-driven "
            "(tier 3) prediction.",
            f"Model metrics on the {m['n']} steps with both a prediction and a measurement; baselines on the "
            "steps where every comparator has a value (their own n).",
            "bias = mean(predicted - actual): negative means the model under-predicts.",
        ],
    }


def _baselines(sid: str, w: pd.DataFrame) -> dict:
    out: dict[str, Any] = {
        "clear_sky_persistence": {"measured": False, "reason": "the app has no clear-sky persistence baseline"}
    }
    try:
        from src.ingestion.validation import compare

        res = compare(sid, rep=w.assign(holdout=True))
    except Exception as exc:  # noqa: BLE001  (e.g. a site without a cleaned record for the baselines)
        reason = f"baselines could not be computed for this site ({type(exc).__name__})"
        for k in ("persistence_step", "persistence_day", "climatology_hour", "pvwatts"):
            out[k] = {"measured": False, "reason": reason}
        return out
    comps = res.get("comparators") or {}
    for k in ("persistence_step", "persistence_day", "climatology_hour", "pvwatts"):
        cm = comps.get(k)
        if cm is None:
            out[k] = {
                "measured": False,
                "reason": "; ".join(res.get("failed") or [])
                or ("no fitted capacity for PVWatts" if k == "pvwatts" else "not computed"),
            }
        else:
            out[k] = {"mae_w": _r(cm["mae_w"]), "n_rows": cm["n_rows"], "n_days": cm["n_days"]}
    if "expected_w" in comps:
        out["model_on_same_rows"] = {"mae_w": _r(comps["expected_w"]["mae_w"]), "n_rows": comps["expected_w"]["n_rows"]}
    out["note"] = (
        "climatology is fitted on the days OUTSIDE this period; persistence uses the measured value one step "
        "(or one day) earlier, never a filled one"
    )
    return out


# the app's own wording (reports.context, app/components/target_forecast.py): stored errors are replay errors on
# measured weather, never the day-ahead error of a forecast-weather prediction
TIER3_NOT_MEASURED = {
    "measured": False,
    "reason": "tier-3 error not measured: day-ahead error on forecast weather has "
    "never been measured on this record; the stored errors are replay errors on measured weather",
}


# --------------------------------------------------------------------------- 6. get_validation_metrics
def get_validation_metrics(site_id: str) -> dict:
    """Only the stored validation results (the site's own held-out days); nothing is recomputed."""
    sid, err = _site(site_id)
    if err:
        return {**err, "tool": "get_validation_metrics"}
    import reports._util as U
    from reports.context import validation_rows

    meta = _meta(sid)
    c = context(sid)
    rows, basis = validation_rows(sid, U.current_run(sid, meta), meta)
    src_ = "site registry record (site.json 'validation') or the per-model test metrics stored with each model"
    if not rows:
        return {
            "ok": True,
            "tool": "get_validation_metrics",
            "context": c,
            "measured": False,
            "reason": "no stored validation result for this site",
            "source": src_,
            "caveats": _base_caveats(c),
        }
    comps = [
        {
            "comparator": r[0],
            "mae_w": _r(r[1]),
            "nmae_pct_of_capacity": _num(r[2])
            if r[2] != NOT_MEASURED
            else {"measured": False, "reason": "no recorded capacity"},
            "n_rows": r[3],
            "n_days": r[4] if r[4] != "not recorded" else None,
            "mae_ci95_w": [_num(x) for x in re.findall(r"-?[\d.]+", str(r[5]))] or None,
        }
        for r in rows
    ]
    v = meta.get("validation") or {}
    out = {
        "ok": True,
        "tool": "get_validation_metrics",
        "context": c,
        "measured": True,
        "basis": basis,
        "comparators": comps,
        "tier3_forecast_error": TIER3_NOT_MEASURED,
        "source": src_,
        "caveats": _base_caveats(c),
    }
    if v:
        out["decision"] = {"passes": bool(v.get("passes")), "failed_conditions": list(v.get("failed") or [])}
        cov = v.get("interval_coverage") or {}
        if cov:
            out["interval_coverage"] = {
                "coverage_pct": _r(100 * cov["coverage"], 1),
                "n_rows": cov["n_rows"],
                "nominal_pct": _r(100 * cov["nominal"], 0),
            }
    return out
