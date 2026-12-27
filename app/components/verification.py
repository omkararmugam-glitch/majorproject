"""Immutable issued forecasts, exact site/time matching and forward-only scoring."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from app.components import activity as db
from src.tomorrow import site_zone


def _save(site, issued, version, entries):
    issue = db.utc_iso(issued)
    rows = []
    for product, start, end, unit, value, status, source in entries:
        target = db.utc_iso(start)
        if target <= issue:
            continue
        number = float(value) if pd.notna(value) and np.isfinite(value) else None
        rows.append((site, product, issue, target, db.utc_iso(end), unit, number, status, version, source))
    if not rows:
        return 0
    with db.connection() as con:
        con.executemany("INSERT INTO issued_values VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING", rows)
        return con.total_changes


def extend_hourly_record(site, record, start, *, as_of):
    """Append completed, same-site hourly readings available when the forecast began."""
    from src.config import CFG
    from src.site_outlook import HOUR

    if not db.db_path().exists():
        return record
    with db.connection() as con:
        actuals = pd.read_sql_query(
            """SELECT target,actual FROM verified_readings
               WHERE site=? AND unit='W' AND until_utc=target
               AND target>=? AND target<? AND attached<=? ORDER BY target""", con,
            params=(site, db.utc_iso(start - 90 * 24 * HOUR), db.utc_iso(start - HOUR),
                    db.utc_iso(as_of)))
    if actuals.empty or CFG.TIME_COL not in record:
        return record
    old = pd.to_datetime(record[CFG.TIME_COL])
    if old.sort_values().diff().median() != HOUR:
        return record
    if old.dt.tz is not None:
        old = old.dt.tz_convert(start.tz).dt.tz_localize(None)
        record = record.assign(**{CFG.TIME_COL: old})
    local = pd.to_datetime(actuals.target, utc=True).dt.tz_convert(start.tz).dt.tz_localize(None)
    extra = pd.DataFrame({CFG.TIME_COL: local, CFG.TARGET: actuals.actual})
    extra = extra[(local > old.max()) & (local == local.dt.floor("h"))]
    return pd.concat([record, extra], ignore_index=True) if not extra.empty else record


def save_outlook(site, frame, version, issued=None, *, job=None):
    """Keep the first issue per rolling lead band, weather mode and version."""
    now = pd.Timestamp.now(tz="UTC") if issued is None else pd.Timestamp(issued)
    first = db.utc_iso(frame.index[0])
    last = db.utc_iso(frame.index[-1])
    with db.connection() as con:
        from app.components.outlook_archive import complete_issue, initialize, snapshot
        initialize(con)
        if job is not None:
            slot, token = job
            complete_issue(con, site, slot, version, token, now)
        if not snapshot(con, site, version, now, frame):
            return 0
        seen = set(map(tuple, con.execute("""SELECT target,product FROM issued_values
             WHERE site=? AND target BETWEEN ? AND ? AND version=? AND product LIKE 'Rolling %'""",
                               (site, first, last, version)).fetchall()))
        rows = []
        for i, row in enumerate(frame.itertuples()):
            lead = "24h" if i < 24 else "week" if i < 168 else "month"
            product = "Rolling " + lead + (" weather" if row.weather else " local")
            target = db.utc_iso(row.Index)
            if row.Index <= now or (target, product) in seen:
                continue
            rows.append((site, product, db.utc_iso(now), target, target, "W", float(row.kWh * 1000),
                         "predicted", version, row.source))
        con.executemany("INSERT OR IGNORE INTO issued_values VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def save_day(site, frame, version):
    a = frame.attrs
    if a.get("site_id") != site or a.get("mode") != "Forecast" or frame.empty:
        return 0
    issued = pd.Timestamp(a["issued_utc"])
    clock = pd.Timestamp(frame.timestamp.iloc[0]).tz
    lead = (pd.Timestamp(a["day"]).date() - issued.tz_convert(clock).date()).days
    if lead < 1:
        return 0
    product = "Day ahead" if lead == 1 else f"{lead} days ahead"
    entries = [(product, r.timestamp, r.timestamp, "W", r.predicted_power_w, r.status, r.weather_source)
               for r in frame.itertuples()]
    start = pd.Timestamp(a["day"], tz=clock)
    end = start + pd.DateOffset(days=1)
    step = pd.Timedelta(minutes=a["step_minutes"])
    if (np.isfinite(frame.predicted_power_w).all() and
            pd.DatetimeIndex(frame.timestamp).equals(pd.date_range(start, end, freq=step, inclusive="left"))):
        energy = frame.predicted_power_w.sum() * a["step_minutes"] / 60000
        entries.append((product, start, end, "kWh", energy, "total", frame.weather_source.iloc[0]))
    return _save(site, issued, a.get("issued_version", version), entries)


def save_month(site, result, version, zone):
    entries = []
    for row in result["days"].itertuples():
        start = pd.Timestamp(row.day).tz_localize(zone)
        entries.append(("Month P50", start, start + pd.DateOffset(days=1), "kWh",
                        row.p50_wh / 1000, "total", row.rung))
    return _save(site, result["issued_utc"], result.get("issued_version", version), entries)


def save_target(site, result, version, issued):
    if result.get("tier") != "3" or result.get("fault_injected") or result.get("value") is None:
        return 0
    target = result["target"]
    power = result["unit"] == "W"
    start = target["start_utc"]
    return _save(site, issued, version, [
        ("Target " + result["granularity"], start, start if power else target["end_utc"],
         "W" if power else "kWh", result["value"] if power else result["value"] / 1000,
         "predicted", str(result.get("model") or "forecast weather"))])


def persist(fn, site, result, *args):
    """Archive outside Streamlit's forecast cache so failed writes can be retried."""
    import streamlit as st
    from src.ingestion.train import current_version
    try:
        # Reopening a chart or table must not repeat the same SQLite write transaction.
        if fn is save_day:
            attrs = result.attrs
            path = db.db_path()
            key = f"saved_day@{site}"
            stamp = (path, attrs["day"], attrs["issued_utc"], attrs.get("issued_version"))
            if path.exists():
                info = path.stat()
                if info.st_size and st.session_state.get(key) == (stamp, info.st_ino):
                    return
            fn(site, result, attrs.get("issued_version") or str(current_version(site)), *args)
            st.session_state[key] = (stamp, path.stat().st_ino)
        else:
            fn(site, result, str(current_version(site)), *args)
    except (sqlite3.Error, OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f"Forecast available but saving it failed. Refresh to retry. {exc}")


_BASE = """
SELECT product,issued,target,until_utc,unit,value,status,version,source,NULL AS logged
FROM issued_values WHERE site=? AND target>=?
UNION ALL
SELECT 'Live',issue_time_utc,target_time_utc,target_time_utc,'W',predicted_w,
       CASE WHEN in_metrics=1 THEN 'predicted' ELSE 'night' END,
       COALESCE(model_version,'unknown'),model_name,actual_w
FROM forecasts WHERE site_id=? AND mode='live' AND target_time_utc>=?
"""


def _completed(frame, now):
    """Rolling power represents the hour beginning at target. Other products retain their own end."""
    rolling = frame["product"].str.startswith("Rolling ", na=False)
    return (frame.until_utc <= now) & (~rolling | (frame.target + pd.Timedelta(hours=1) <= now))


def history(site, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    since = db.utc_iso(now - pd.Timedelta(days=92))
    if not db.db_path().exists():
        return pd.DataFrame()
    with closing(sqlite3.connect(db.db_path().resolve().as_uri() + "?mode=ro", uri=True)) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "issued_values" not in tables:
            if "forecasts" not in tables:
                return pd.DataFrame()
            sql = _BASE.split("UNION ALL")[1]
            df = pd.read_sql_query(sql, con, params=(site, since))
            df["actual"] = df["logged"]
        else:
            df = pd.read_sql_query(f"""WITH f AS ({_BASE})
                SELECT f.*,COALESCE(f.logged,a.actual) AS actual FROM f
                LEFT JOIN verified_readings a ON a.site=? AND f.target=a.target
                AND f.until_utc=a.until_utc AND f.unit=a.unit WHERE f.issued < f.target""",
                                   con, params=(site, since, site, since, site))
    if df.empty:
        return df
    for c in ("issued", "target", "until_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df = df.loc[df.issued < df.target].sort_values(["target", "issued"])
    df.loc[~_completed(df, now), "actual"] = np.nan
    df["actual_basis"] = np.where(df.actual.notna(), "meter", "")
    _integrate_complete_days(df, now)
    return df


def _integrate_complete_days(df, now):
    """Estimate kWh only from a complete day of matched power on the issued grid."""
    pending = df[(df.unit == "kWh") & (df.until_utc <= now) & df.actual.isna()]
    if pending.empty:
        return
    power = df[(df.unit == "W") & df["product"].isin(["Day ahead", "2 days ahead", "3 days ahead"])]
    if power.empty:
        return
    # A direct meter total always wins. Do not interpolate missing meter samples.
    totals = {}
    for _, g in power.groupby(["issued", "product", "version"]):
        times = pd.DatetimeIndex(g.target)
        if len(times) < 2 or g.actual.isna().any():
            continue
        step = times[1] - times[0]
        if step <= pd.Timedelta(0) or step > pd.Timedelta(hours=1) or not (times[1:] - times[:-1] == step).all():
            continue
        key = (times[0], times[-1] + step)
        totals[key] = float(g.actual.sum()) * step.total_seconds() / 3600000
    for row in pending.itertuples():
        value = totals.get((row.target, row.until_utc))
        if value is not None:
            df.loc[row.Index, ["actual", "actual_basis"]] = [value, "integrated power"]


def attach(site, frame, meta, source, now=None):
    """Match exact UTC instants. Never silently convert an absent reading to zero."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    data = frame.rename(columns=lambda c: str(c).strip().lower())
    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names.")
    for key in ("site_id", "site"):
        if key in data:
            data = data[data[key].astype(str).str.strip() == site]
    choices = {"ac_power_w": ("W", 1), "power_w": ("W", 1), "actual_w": ("W", 1), "power_kw": ("W", 1000), "energy_kwh": ("kWh", 1)}
    found = [k for k in choices if k in data]
    if "timestamp" not in data or len(found) != 1 or data.empty:
        raise ValueError("Provide timestamp and one measured power or energy column for the selected site.")
    col = found[0]
    unit, factor = choices[col]
    data = data.dropna(subset=[col])
    if data.empty:
        raise ValueError("Fill in measured values before uploading the template.")
    zone = site_zone(meta)[0]
    try:
        explicit = data.timestamp.astype(str).str.strip().str.contains(r"(?:[Zz]|[+-]\d{2}:?\d{2})$")
        if explicit.any() and not explicit.all():
            raise ValueError("Inconsistent timestamp offsets")
        t = pd.to_datetime(data.timestamp, format="mixed", errors="raise", utc=bool(explicit.all()))
        if t.dt.tz is None:
            t = t.dt.tz_localize(zone, ambiguous="raise", nonexistent="raise")
        t = t.dt.tz_convert("UTC")
    except Exception as exc:
        raise ValueError("Use unambiguous site-local timestamps or ISO UTC timestamps ending in Z.") from exc
    if t.isna().any() or not t.eq(t.dt.floor("s")).all():
        raise ValueError("Missing timestamp or fractional second. Check the readings.")
    values = pd.to_numeric(data[col], errors="coerce") * factor
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Readings must be finite, non-negative numbers.")
    readings = pd.DataFrame({"target": t, "actual": values}).drop_duplicates()
    if readings.target.duplicated().any():
        raise ValueError("Conflicting readings at the same timestamp. Resolve duplicates first.")
    forecasts = history(site, now)
    if forecasts.empty:
        return 0
    eligible = forecasts[(forecasts.unit == unit) & _completed(forecasts, now) & forecasts.value.notna()]
    if unit == "kWh":
        local = eligible.target.dt.tz_convert(zone)
        eligible = eligible[(local == local.dt.normalize()) &
                            (local + pd.DateOffset(days=1) == eligible.until_utc.dt.tz_convert(zone))]
    matched = eligible.merge(readings, on="target", suffixes=("_old", ""))
    if matched.empty:
        return 0
    existing = matched.actual_old.notna() & matched.actual_basis.eq("meter")
    if not np.allclose(matched.actual_old[existing].astype(float), matched.actual[existing], rtol=0, atol=1e-6):
        raise ValueError("A different measurement is already stored for one of these targets.")
    matched = matched.drop_duplicates(["target", "until_utc"])
    stamp = db.utc_iso(now)
    rows = [(site, db.utc_iso(r.target), db.utc_iso(r.until_utc), unit, float(r.actual), source, stamp)
            for r in matched.itertuples()]
    with db.connection() as con:
        con.execute("BEGIN IMMEDIATE")
        con.executemany("INSERT INTO verified_readings VALUES (?,?,?,?,?,?,?) ON CONFLICT DO NOTHING", rows)
        added = con.total_changes
        if added < len(rows):
            for r in rows:
                stored = con.execute("SELECT actual FROM verified_readings WHERE site=? AND target=? "
                                     "AND until_utc=? AND unit=?", r[:4]).fetchone()[0]
                if abs(stored - r[4]) > 1e-6:
                    raise ValueError("A different measurement was saved concurrently. Check the archive.")
        if unit == "W":
            con.executemany("""UPDATE forecasts SET actual_w=?,actual_source=?,actual_attached_at=?
                WHERE site_id=? AND mode='live' AND target_time_utc=? AND actual_w IS NULL
                AND issue_time_utc<target_time_utc""", [(r[4], source, stamp, site, r[1]) for r in rows])
    return added


def sync_record(site, meta, history_frame):
    """On site visits, match newly available meter rows from this site's own cleaned record."""
    from src.schema import POWER, TIMESTAMP
    from src.site_data import has_record, load_site_clean
    if history_frame.empty or not has_record(site):
        return 0
    pending = history_frame[(history_frame.unit == "W") & history_frame.actual.isna() &
                            history_frame.value.notna() & (history_frame.target <= pd.Timestamp.now(tz="UTC"))]
    if pending.empty:
        return 0
    record = load_site_clean(site)
    measured = record[record["provenance"].eq("MEASURED") & np.isfinite(record[POWER]) & (record[POWER] >= 0)]
    zone = site_zone(meta)[0]
    local = pending.target.dt.tz_convert(zone).dt.tz_localize(None)
    data = measured.loc[measured[TIMESTAMP].isin(local), [TIMESTAMP, POWER]]
    if data.empty:
        return 0
    return attach(site, data.rename(columns={TIMESTAMP: "timestamp", POWER: "power_w"}), meta, "site meter record")


def compare_rolling(frame, now=None):
    """Pair weather and local outlooks only within the same hourly issue cycle for this site."""
    if frame.empty:
        return pd.DataFrame()
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    hour = pd.Timedelta(hours=1)
    data = frame.loc[frame["product"].str.fullmatch(r"Rolling (24h|week|month) (weather|local)", na=False)
                     & frame.unit.eq("W") & frame.status.eq("predicted")
                     & (frame.issued < frame.target) & (frame.target + hour <= now)].copy()
    if data.empty:
        return pd.DataFrame()
    data[["band", "mode"]] = data["product"].str.split(" ", expand=True).iloc[:, 1:].to_numpy()
    # Derive the cycle relative to the target so half-hour time zones also align.
    data["lead"] = np.ceil((data.target - data.issued) / hour).astype(int)
    keys = ["version", "band", "target", "lead"]
    data = data.sort_values("issued").drop_duplicates(keys + ["mode"])
    valid = np.isfinite(data.value.astype(float)) & np.isfinite(data.actual.astype(float))
    data = data.loc[valid & data.actual.ge(0) & data.value.ge(0)]
    paired = data[data["mode"] == "weather"].merge(
        data[data["mode"] == "local"], on=keys, suffixes=("_weather", "_local"), validate="one_to_one")
    paired = paired[paired.actual_weather.eq(paired.actual_local)]
    result = []
    for (version, band), rows in paired.groupby(["version", "band"]):
        rows = rows.sort_values("lead", ascending=False).drop_duplicates("target")
        a = rows.actual_weather
        weather = (rows.value_weather - a).abs().mean()
        local = (rows.value_local - a).abs().mean()
        result.append({"Version": version, "Lead band": band, "Paired hours": len(rows),
                       "Weather MAE (W)": weather, "Local MAE (W)": local,
                       "Weather skill (%)": 100 * (1 - weather / local) if local > 0 else None})
    return pd.DataFrame(result)


def evaluate(frame, meta, now=None):
    """Score one first-issued estimate per target per product, using completed site-local days."""
    if frame.empty:
        return [], []
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    zone = site_zone(meta)[0]
    today = now.tz_convert(zone).date()
    capacity = meta.get("rated_capacity_w")
    data = frame[(frame.issued < frame.target) & _completed(frame, now) &
                 frame.value.notna() & frame.status.ne("night")].sort_values("issued")
    data = data.drop_duplicates(["product", "unit", "target", "until_utc"]).copy()
    data["age"] = (pd.Timestamp(today) - data.target.dt.tz_convert(zone).dt.tz_localize(None).dt.normalize()).dt.days
    data = data[data.age.between(1, 90)]
    data["err"] = data.value.astype(float) - data.actual.astype(float)
    metrics, notices = [], []
    for (product, unit, version), group in data.groupby(["product", "unit", "version"]):
        for days in (7, 30, 90):
            window = group[group.age <= days]
            error = window.err.dropna()
            if window.empty:
                continue
            mae = error.abs().mean() if len(error) else None
            metrics.append({"Forecast": product, "Version": version, "Unit": unit, "Days": days,
                            "Matched": len(error), "Due": len(window), "MAE": mae,
                            "RMSE": float(np.sqrt((error ** 2).mean())) if len(error) else None,
                            "Bias": error.mean() if len(error) else None,
                            "nMAE (%)": 100 * mae / capacity if unit == "W" and capacity and capacity > 0
                            and mae is not None else None})
        if product != "Day ahead" or unit != "W" or not capacity or capacity <= 0:
            continue
        # Compare two full recent weeks against a separate four-week reference, by local day.
        daily = group.assign(ae=group.err.abs()).groupby("age").ae.agg(["mean", "count", "size"])
        daily = daily[(daily["count"] >= 4) & (daily["count"] >= .8 * daily["size"])]["mean"]
        weeks = [daily[daily.index.isin(range(a, b))] for a, b in ((1, 8), (8, 15), (15, 43))]
        if all(len(w) >= minimum for w, minimum in zip(weeks, (5, 5, 20))):
            recent, previous, reference = [w.mean() for w in weeks]
            if min(recent, previous) > max(reference * 1.25, reference + .01 * capacity):
                notices.append(f"Day-ahead error rose for two weeks on version {version}. "
                               f"Weekly MAE was {previous:.1f} and {recent:.1f} W versus {reference:.1f} W before. "
                               "Check sensor quality, outages and weather inputs. If those checks pass, "
                               "retrain and compare the replacement on unseen days before switching.")
    return metrics, notices


def _summary_stamp(site):
    from pathlib import Path
    from src.registry import site_dir
    from src.site_data import record_paths

    def stamp(path):
        try:
            info = path.stat()
            return path, info.st_mtime_ns, info.st_size
        except FileNotFoundError:
            return path, None, None

    path = db.db_path()
    # Invalidate on new issues, readings, model changes and the next matching minute.
    paths = (path, Path(str(path) + "-wal"), site_dir(site) / "site.json", *record_paths(site))
    return (site, pd.Timestamp.now(tz="UTC").floor("min"), *(stamp(p) for p in paths))


def render(site, *, show=True):
    import streamlit as st
    from src.registry import site_metadata
    from src.tomorrow import ForecastRefused
    # The summary still syncs measurements and displays any alerts.
    meta = site_metadata(site)
    frame = None
    stamp = None
    try:
        if not show:
            stamp = _summary_stamp(site)
            previous = st.session_state.get("_verification_alerts")
            if previous and previous[0] == stamp:
                for msg in previous[1]:
                    st.warning(msg)
                return
        frame = history(site)
        if sync_record(site, meta, frame):
            frame = history(site)
    except (OSError, sqlite3.Error, pd.errors.DatabaseError, ValueError, KeyError, ForecastRefused) as exc:
        stamp = None
        st.warning(f"Automatic meter matching unavailable. {exc}")
        if frame is None:
            return
    try:
        scores, alerts = evaluate(frame, meta)
    except (ForecastRefused, ValueError) as exc:
        st.warning(str(exc))
        return
    for msg in alerts:
        st.warning(msg)
    if not show:
        if stamp is not None:
            st.session_state["_verification_alerts"] = (stamp, alerts)
        return
    with st.container():
        try:
            if frame.empty:
                st.info("No recent forecasts saved. Open Overview or issue a live forecast to start tracking.")
                return
            zone, label = site_zone(meta)
            view_mode = st.segmented_control("Verification view", ["Accuracy", "Add readings", "Comparisons"],
                                             default="Accuracy", required=True, label_visibility="collapsed",
                                             key=f"verify_mode_{site}")
            if view_mode == "Add readings":
                st.caption(f"Site time {label}. The app checks this site's measured record when you open My Sites.")
                st.write("Upload meter readings for this site. Use timestamp and one column named power_w, ac_power_w, "
                         "power_kw or energy_kwh. Daily energy uses local midnight at the start of the day. "
                         "Use local time or UTC with Z. Optional site_id must match this site.")
                due = frame[(frame.unit == "W") & frame.value.notna() & frame.actual.isna()
                            & _completed(frame, pd.Timestamp.now(tz="UTC"))]
                if due.empty:
                    st.caption("No completed power readings are waiting for a match.")
                template = due[["target"]].drop_duplicates().rename(columns={"target": "timestamp"})
                if not template.empty:
                    template["timestamp"] = template.timestamp.dt.tz_convert(zone).dt.strftime("%Y-%m-%dT%H:%M:%S%z")
                    template["power_w"] = ""
                    template["site_id"] = site
                    st.download_button("Download meter template", template.to_csv(index=False), "meter_readings.csv",
                                       "text/csv", key=f"meter_template_{site}")
                up = st.file_uploader("Measured generation", type=["csv"], key=f"verification_file_{site}")
                if up and st.button("Match readings", key=f"verification_attach_{site}"):
                    up.seek(0)
                    count = attach(site, pd.read_csv(up), meta, up.name)
                    frame = history(site)
                    if count:
                        st.success(f"Saved {count} new measured values.")
                    else:
                        st.info("No new matches. Check site, units and timestamps. Future readings are ignored.")
                    scores, alerts = evaluate(frame, meta)
                    for msg in alerts:
                        st.warning(msg)
            elif view_mode == "Accuracy":
                if scores and not any(s["Matched"] for s in scores):
                    st.caption("Awaiting matched meter readings for a completed day.")
                if scores:
                    st.dataframe(pd.DataFrame(scores).round(3), hide_index=True, width="stretch")
                else:
                    st.info("Scores appear after the first forecast day ends and measured readings arrive.")
                st.caption("Last 7, 30 and 90 completed local days. The first forecast per product and target counts. "
                           "Night rows are excluded from power errors. Positive bias means overprediction. "
                           "nMAE uses rated capacity. Daily energy uses meter totals or a full day of integrated meter readings.")
                with st.expander("How the retraining alert works"):
                    st.write("For the same day-ahead model version, both recent weeks must exceed the previous "
                             "four-week mean daily MAE by more than 25% and 1% of capacity in watts. Each week needs "
                             "five measured days and the reference needs 20. Each day needs at least four matches "
                             "and 80% coverage. This is a review rule. The app never retrains automatically.")
            else:
                paired = compare_rolling(frame)
                st.markdown("#### Does weather improve this site's predictions?")
                if paired.empty:
                    st.caption("Waiting for weather and local predictions issued in the same hourly cycle "
                               "with a meter reading for the completed hour.")
                else:
                    st.dataframe(paired.round(2), hide_index=True, width="stretch")
                    st.caption("First matching cycle per target, version and lead band. Includes zero output. "
                               "Positive skill means lower average error with weather. A perfect local baseline "
                               "has no percentage score. Small samples are preliminary.")
                frame["error"] = frame.value.astype(float) - frame.actual.astype(float)
                st.caption("Recent issues, including repeated forecasts. Times in the CSV are UTC.")
                view = frame.drop(columns="logged").sort_values(["issued", "target"], ascending=[False, True])
                st.dataframe(view.head(100), hide_index=True, width="stretch")
                st.download_button("Download forecast comparisons", view.to_csv(index=False), "forecast_comparisons.csv",
                                   "text/csv", key=f"verification_out_{site}")
        except (OSError, sqlite3.Error, pd.errors.DatabaseError, ValueError, ForecastRefused) as exc:
            st.warning(f"Could not verify forecasts. {exc}")
