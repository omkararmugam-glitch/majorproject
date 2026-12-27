"""CSV downloads: the cleaned dataset (every kept row with its quality flag and provenance), the quarantine table, and
the forecast predictions. Each file starts with ``# key: value`` lines naming the site, run, timezone and commit;
timestamps are written as the app stores them (site local), never converted."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from reports import _util as U
from reports.context import NothingToReport, _meta, _quarantine, replay_rows


def _head(site_id: str, run_id: str, what: str, meta: dict, extra: Optional[dict] = None) -> str:
    off = meta.get("utc_offset_hours")
    items = {"report": what, "site": site_id, "run (model version)": run_id,
             "timezone": ("site local, " + U.offset_text(off)) if off is not None else
             "site clock (UTC offset not established)", "app commit": U.commit(),
             "dataset identity": meta.get("dataset_identity") or U.NOT_RECORDED, **(extra or {})}
    return "".join(f"# {k}: {U.scrub(str(v))}\n" for k, v in items.items())


def cleaned_csv(site_id: str, run_id: Optional[str] = None) -> bytes:
    from src.site_data import load_site_clean
    meta = _meta(site_id)
    run = run_id or U.current_run(site_id, meta)
    try:
        df = load_site_clean(site_id)
    except Exception as exc:  # noqa: BLE001
        raise NothingToReport(f"no cleaned record is stored for {site_id} ({type(exc).__name__})") from exc
    df = df.copy()
    if "quality_flag" in df:
        df["quality_flag"] = df["quality_flag"].fillna("").replace("", "none (passed every check)")
    head = _head(site_id, run, "cleaned dataset: every kept row, with its quality flag and provenance", meta,
                 {"rows": f"{len(df):,}", "timestamp column": "timestamp, site local as stored by the app (clock "
                  "repairs listed in the Data report are already applied)",
                  "units": "power W, irradiance W/m², temperatures °C, wind m/s"})
    return (head + df.to_csv(index=False, date_format="%Y-%m-%d %H:%M:%S")).encode("utf-8")


def quarantine_csv(site_id: str, run_id: Optional[str] = None) -> bytes:
    meta = _meta(site_id)
    run = run_id or U.current_run(site_id, meta)
    q = _quarantine(site_id, run)
    if q is None:
        raise NothingToReport(f"no quarantine record is stored for {site_id}")
    head = _head(site_id, run, "quarantine table: rows removed at intake, with the reason", meta,
                 {"rows": f"{len(q):,}", "timestamps": "as they appear in the uploaded file"})
    return (head + q.to_csv(index=False)).encode("utf-8")


def _iso(ts: pd.Series, off: Optional[float]) -> pd.Series:
    t = pd.to_datetime(ts)
    if off is None:
        return t.dt.strftime("%Y-%m-%dT%H:%M:%S")
    return t.dt.tz_localize(U.tzinfo(off)).map(lambda x: x.isoformat())


def _kw(s: pd.Series) -> pd.Series:
    return (pd.to_numeric(s, errors="coerce") / 1000.0).round(6)


def predictions_csv(site_id: str, run_id: Optional[str] = None, opts: Optional[dict] = None) -> bytes:
    """timestamp (site local ISO with offset), predicted_kw, lower_90_kw, upper_90_kw, mode, model_version, tier."""
    from src.config import CFG
    opts = dict(opts or {})
    meta = _meta(site_id)
    run = run_id or U.current_run(site_id, meta)
    off = meta.get("utc_offset_hours")
    tier = (meta.get("tier_record") or {}).get("tier") or meta.get("tier") or "not classified"
    pct = int(round(100 * (1 - CFG.CONFORMAL_ALPHA)))
    mode = (opts.get("mode") or "Replay").capitalize()
    if mode == "Month":
        raise NothingToReport("the Month view is shown on the page only (no export yet)")
    if mode == "Forecast":
        f = opts.get("forecast")
        if f is None or len(pd.DataFrame(f)) == 0:
            raise NothingToReport("no forecast has been drawn on the Forecast page in this session")
        a = getattr(f, "attrs", {}) or {}
        out = pd.DataFrame(f)[["timestamp", "predicted_power_w", "interval_low", "interval_high", "status",
                               "weather_tier", "weather_source"]].assign(mode="forecast")
        head = _head(site_id, run, "forecast rows (not in the uploaded file)", meta,
                     {"tier": f"capability tier {tier}", "forecast day": str(a.get("day")),
                      "times": str(a.get("timezone")), "interval": str(a.get("interval_note")),
                      "actual": "none: it has not happened", "expected error": "none: tier-3 error not measured"})
        return (head + out.to_csv(index=False)).encode("utf-8")
    if mode == "Live":
        prof = (opts.get("live") or {}).get("profile")
        if prof is None or len(pd.DataFrame(prof)) == 0:
            raise NothingToReport("no live forecast has been drawn on the Forecast page in this session")
        p = pd.DataFrame(prof)
        out = pd.DataFrame({"timestamp": _iso(p["timestamp"], off), "predicted_kw": _kw(p["predicted_pmax"]),
                            f"lower_{pct}_kw": np.nan, f"upper_{pct}_kw": np.nan, "mode": "live",
                            "model_version": str((opts.get("live") or {}).get("model_name") or run), "tier": tier})
        extra = {"interval": "none in Live mode: calibrated on measured weather; tier-3 error not measured",
                 "weather": "forecast (tier 3)"}
    else:
        df, w = replay_rows(site_id, opts)
        out = pd.DataFrame({"timestamp": _iso(df["local"], off), "predicted_kw": _kw(df["predicted"]),
                            f"lower_{pct}_kw": _kw(df["low"]), f"upper_{pct}_kw": _kw(df["high"]),
                            "mode": "replay-hypothetical" if w["hypothetical"] else "replay",
                            "model_version": df["version"].astype(str), "tier": tier})
        extra = {"window": f"{w['start']:%Y-%m-%d %H:%M} to {w['end']:%Y-%m-%d %H:%M} (end exclusive)",
                 "filter": w["filter"], "weather": "measured on site (tier 1)",
                 "empty cells": "no prediction (outside the validity domain) or no valid interval (A7)"}
    head = _head(site_id, run, f"forecast predictions ({mode})", meta,
                 {"tier": f"capability tier {tier}", "interval level": f"{pct} %", **extra})
    return (head + out.to_csv(index=False)).encode("utf-8")
