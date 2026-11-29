"""Sites: register by location, the forecast archive with hour / day / week / month views, and the live card.

No new navigation item: Sites composes these. Refusals are slate (never red); numbers are monospace; no emoji.
An UNVALIDATED site shows no error figure at all: not greyed, absent.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components import aggregates as AG
from app.components import activity, fmt, ui
from app.theme import token
from src.config import CFG

STATE_LABEL = {"VALIDATED": "VALIDATED", "ACCUMULATING": "ACCUMULATING", "UNVALIDATED": "UNVALIDATED"}
CAND_KEY, PLACE_KEY = "live_geocode_candidates", "live_geocode_place"


def state_badge(state: str) -> str:
    tone = {"VALIDATED": "ok", "ACCUMULATING": "caution"}.get(state, "refused")
    return f'<span class="chip card-{tone}-head">{ui.e(STATE_LABEL.get(state, state))}</span>'


def is_live_site(site_id: str) -> bool:
    from src.registry import site_metadata
    return bool(site_metadata(site_id).get("live_site"))


# --------------------------------------------------------------------------- registration
def register_view() -> None:
    from src.site_state import TECHNOLOGY_GAMMA, MOUNTINGS, ArrayFields, register_live_site
    from src.weather import client as W
    from src.weather import WeatherUnavailable
    with st.form("live_geocode"):
        c1, c2 = st.columns([1, 3])
        country = c1.text_input("Country (ISO code)", value="IN", max_chars=2)
        name = c2.text_input("Search a place", placeholder="Pune")
        go = st.form_submit_button("Search")
    if go and name.strip():
        try:
            st.session_state[CAND_KEY] = W.geocode(name, country or None)
        except WeatherUnavailable as exc:
            ui.error_state("Geocoding unavailable", str(exc)[:200], "try again later.", glyph="offline")
            return
    cands = st.session_state.get(CAND_KEY)
    if not cands:
        if cands is not None:
            ui.empty_state("No place found", "The search returned nothing for that country.", "check the spelling.")
        return
    labels = [f"{c['name']}, {c.get('admin1') or '—'}, {c.get('country')} · {c['latitude']:.4f}, {c['longitude']:.4f}"
              f" · {fmt.num(c.get('elevation'), 'irradiance', 'm')} · {c.get('timezone')}" for c in cands]
    pick = st.radio("Results", range(len(cands)), format_func=lambda i: labels[i], label_visibility="collapsed")
    place = cands[pick]
    lat = float(place["latitude"])
    with st.form("live_array"):
        st.markdown("**The array** (what location cannot tell you). Leave a field empty to use its default, which is "
                    "then marked **assumed** on the site row and on every card.")
        a1, a2, a3 = st.columns(3)
        cap = a1.number_input("Rated capacity (kWp), required", min_value=0.0, value=None, step=0.5,
                              placeholder="required: no default")
        tilt = a2.number_input("Tilt (°)", 0.0, 90.0, value=None, placeholder=f"assumed: {abs(lat):.1f} (≈ latitude)")
        az = a3.number_input("Azimuth (°, pvlib: 180 = south)", 0.0, 359.9, value=None,
                             placeholder=f"assumed: {180 if lat >= 0 else 0} (equator-facing)")
        b1, b2, b3 = st.columns(3)
        mount = b1.selectbox("Mounting", list(MOUNTINGS), index=None, format_func=lambda k: MOUNTINGS[k]["label"],
                             placeholder="assumed: open rack")
        loss = b2.number_input("System losses (fraction)", 0.0, 0.5, value=None, placeholder="assumed: 0.14 (PVWatts)")
        tech = b3.selectbox("Module technology", list(TECHNOLOGY_GAMMA), index=None,
                            format_func=lambda k: f"{k.replace('_', ' ')} ({TECHNOLOGY_GAMMA[k] * 100:+.2f} %/°C)",
                            placeholder="assumed: standard (-0.37 %/°C)")
        ok = st.form_submit_button("Register this site", type="primary")
    if not ok:
        return
    if not cap:
        ui.notice("Rated capacity is required. Without an array size no figure in watts means anything, and there is "
                  "no default.", "refused", "refused", "Not registered")
        return
    try:
        sid = register_live_site(place, ArrayFields(cap, tilt, az, mount, loss, tech))
    except ValueError as exc:
        ui.notice(str(exc), "refused", "refused", "Not registered")
        return
    from app.components import pipeline as P
    st.session_state[P.SITE_KEY] = sid
    st.session_state.pop(CAND_KEY, None)
    st.rerun()


# --------------------------------------------------------------------------- provenance
def provenance(row: pd.Series, meta: dict, state: str) -> None:
    from src.site_state import elevation_flag
    parts = [f"tier {row['weather_tier']}", str(row.get("weather_source") or ""), str(row.get("weather_resolution") or ""),
             f"model {row['model_name']} {row.get('model_version') or ''}".strip(), f"site state {state}"]
    if row["weather_tier"] != "1" and pd.notna(row.get("grid_lat")):
        parts.insert(3, f"grid cell {row['grid_lat']:.3f}, {row['grid_lon']:.3f} ({row['grid_distance_km']:.1f} km "
                        f"from the requested {meta['latitude']:.3f}, {meta['longitude']:.3f})")
        if pd.notna(row.get("grid_elevation_m")):
            req = row.get("requested_elevation_m")
            parts.insert(4, f"elevation requested {fmt.num(req, 'irradiance', 'm')} vs grid cell "
                            f"{fmt.num(row['grid_elevation_m'], 'irradiance', 'm')}")
    st.html('<div class="foot">' + " · ".join(f'<span class="num">{ui.e(p)}</span>' for p in parts if p)
            + f' · computed <span class="num">{ui.e(str(row["issue_time_utc"])[:16])} UTC</span></div>')
    flag = elevation_flag(row.get("requested_elevation_m"), row.get("grid_elevation_m"))
    if flag:
        ui.notice(flag, "caution", "caution", "Elevation difference")


# --------------------------------------------------------------------------- live card (remote sites)
def live_view(site_id: str) -> None:
    from app.components.scheduler import SystemClock, run
    from src.registry import site_metadata
    from src.site_state import permitted, site_state
    from src.weather import WeatherUnavailable
    meta, state = site_metadata(site_id), site_state(site_id)
    st.html('<div class="ui-row">' + state_badge(state) + f'<span>{ui.e(meta.get("label") or site_id)}</span></div>')
    perm = permitted(state, "3", 60, remote=True)
    with st.expander("What this site may not assert"):
        for r in perm.refusals:
            st.markdown(f"- {r}")
    if st.button("Issue forecasts now (live, Tier 3)", key=f"live_issue_{site_id}"):
        try:
            out = run(SystemClock(), site_id, "live", horizons=(30, 60))
        except WeatherUnavailable as exc:
            ui.error_state("Forecast weather unavailable", str(exc)[:200], "try again later.", glyph="offline")
            return
        for s in out["skip_examples"]:
            if "horizon_min" in s:
                ui.notice(s["reason"], "refused", "refused", f"{s['horizon_min']}-min horizon refused")
    df = activity.forecasts(site_id, "live")
    if df.empty:
        ui.empty_state("No live forecasts yet", "Nothing has been issued for this site.", "issue forecasts above.")
        return
    last = df[df["issue_time_utc"] == df["issue_time_utc"].max()]
    off = meta.get("utc_offset_hours", 0)
    ui.data_table(pd.DataFrame({
        "target (site time)": (last["target_time_utc"].dt.tz_localize(None) + pd.Timedelta(hours=off)).dt.strftime("%Y-%m-%d %H:%M"),
        "horizon (min)": last["horizon_min"],
        "physics estimate, uncalibrated (W)": last["predicted_w"]}),
        formats={"horizon (min)": "count", "physics estimate, uncalibrated (W)": "power"}, max_height=360)
    provenance(last.iloc[0], meta, state)


# --------------------------------------------------------------------------- archive (replay)
def archive_view(site_id: str) -> None:
    from src.registry import site_metadata
    from src.site_state import site_state
    meta, state = site_metadata(site_id), site_state(site_id)
    df = activity.forecasts(site_id, "replay")
    if df.empty:
        ui.empty_state("No replay archive", "No forecast has been replayed for this site.",
                       "run scripts/live_sites/replay.py.")
        return
    c1, c2 = st.columns([3, 1])
    g = c1.segmented_control("Granularity", list(AG.GRANULARITIES), default="day", required=True,
                             key=f"agg_{site_id}", label_visibility="collapsed")
    level = c2.segmented_control("Interval level", ["90 %", "95 %"], default="90 %", required=True,
                                 key=f"agg_level_{site_id}", label_visibility="collapsed")
    alpha = 0.10 if level == "90 %" else 0.05
    a = AG.aggregate(site_id, "replay", g, alpha)
    rows = a["rows"]
    if g == "hour":
        show = rows.tail(500)
        ui.data_table(pd.DataFrame({"target (site time)": show["local"].dt.strftime("%Y-%m-%d %H:%M"),
                                    "forecast (W)": show["predicted_w"],
                                    "interval": [fmt.interval(lo, hi) for lo, hi in zip(show["interval_low"], show["interval_high"])],
                                    "actual (W)": show["actual_w"], "residual forecast − actual (W)": show["residual_w"],
                                    "model": show["model_name"], "model version": show["model_version"]}),
                      formats={"forecast (W)": "power", "actual (W)": "power",
                               "residual forecast − actual (W)": lambda v: f"{v:+.1f}"}, max_height=420)
    else:
        for v, b in a["by_version"].items():          # each version calibrated on its own rows: never pooled
            if b["a7"]:
                ui.notice(b["a7"]["reason"], "refused", "refused",
                          f"A7_NO_VALID_INTERVAL for {AG.ADJ[g]} totals at {level} (model version {v})")
        ui.data_table(pd.DataFrame({
            g: rows["period"].dt.strftime("%Y-%m-%d" if g != "month" else "%Y-%m"), "model version": rows["model_version"],
            "paired hours": rows["hours"],
            "forecast (Wh)": rows["predicted_wh"], "actual (Wh)": rows["actual_wh"],
            "residual forecast − actual (Wh)": rows["residual_wh"],
            "interval (Wh)": [fmt.MISSING if pd.isna(lo) else f"{lo:,.0f} – {hi:,.0f}"
                              for lo, hi in zip(rows["interval_low_wh"], rows["interval_high_wh"])]}),
            formats={"paired hours": "count", "forecast (Wh)": lambda v: f"{v:,.0f}", "actual (Wh)": lambda v: f"{v:,.0f}",
                     "residual forecast − actual (Wh)": lambda v: f"{v:+,.0f}"}, max_height=420)
        if a["caveat"]:
            ui.note(a["caveat"])
        if g == "week":
            residual_chart(rows, a["boundaries"], site_id)
    provenance(df.iloc[-1], meta, state)
    window_panel(site_id, df)


def residual_chart(rows: pd.DataFrame, boundaries: list | None = None, site_id: str | None = None) -> None:
    """The weekly residual series with its aggregate interval. Shown, not acted on: no detection, no alerting.
    One line per model version (never joined across a change), a rule at each version boundary naming both
    versions, and every recorded event as a shaded span."""
    d = rows.assign(week=rows["period"], low=rows["interval_low_wh"] - rows["predicted_wh"],
                    high=rows["interval_high_wh"] - rows["predicted_wh"])
    base = alt.Chart(d).encode(x=alt.X("week:T", title="Week"))
    layers = [alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=token("text_muted")).encode(y="y:Q")]
    layers += event_spans(site_id, d["week"].min(), d["week"].max() + pd.Timedelta(days=7)) if site_id else []
    if d["low"].notna().any():
        layers.append(base.mark_area(opacity=0.15, color=token("accent")).encode(
            y="low:Q", y2="high:Q", detail="model_version:N"))
    layers.append(base.mark_line(point=True, color=token("prov_model")).encode(
        y=alt.Y("residual_wh:Q", title="Residual, forecast − actual (Wh)"), detail="model_version:N",
        tooltip=[alt.Tooltip("week:T"), alt.Tooltip("model_version:N", title="model version"),
                 alt.Tooltip("residual_wh:Q", format="+,.0f")]))
    if boundaries:
        b = pd.DataFrame([{"at": x["at"], "label": f"{x['from']} → {x['to']}"} for x in boundaries])
        rule = alt.Chart(b).encode(x="at:T")
        layers += [rule.mark_rule(color=token("text"), strokeDash=[4, 3], strokeWidth=2),
                   rule.mark_text(align="left", dx=4, dy=-110, color=token("text")).encode(text="label:N")]
    st.altair_chart(alt.layer(*layers).properties(height=240))


def event_spans(site_id: str, start, end) -> list:
    """Recorded events as shaded spans (a person recorded them; none is ever derived from a residual)."""
    from app.components import activity as A
    ev = A.events(site_id, pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tzinfo is None else start,
                  pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tzinfo is None else end)
    if ev.empty:
        return []
    e = ev.assign(start=ev["start_utc"].dt.tz_localize(None), end=ev["end_utc"].dt.tz_localize(None))
    return [alt.Chart(e).mark_rect(opacity=0.18, color=token("text_muted")).encode(
        x="start:T", x2="end:T", tooltip=[alt.Tooltip("kind:N"), alt.Tooltip("note:N"),
                                          alt.Tooltip("recorded_by:N", title="recorded by")])]


# --------------------------------------------------------------------------- the target control (section 8A)
def target_control(site_id: str, key: str = "target") -> None:
    """Next hour / today / tomorrow, or an explicit date and hour, bounded by the source horizon; granularity options
    filtered by the site-state x tier matrix (unsupported ones are absent, with one line saying why)."""
    from datetime import date as _date, timedelta

    from app.components.target_forecast import forecast_target
    from src.registry import site_metadata
    from src.site_state import site_state
    from src.targets import permitted_granularities, source_horizon
    from src.weather import WeatherUnavailable
    meta, state = site_metadata(site_id), site_state(site_id)
    from src.registry import replays_measured_record
    has_record = replays_measured_record(site_id)
    modes = ["next hour", "today", "tomorrow", "a date"] + (["a date in its measured record"] if has_record else [])
    c1, c2 = st.columns([3, 2])
    mode = c1.segmented_control("Target", modes, default="tomorrow", required=True, key=f"{key}_mode_{site_id}",
                                label_visibility="collapsed")
    tier = "1" if mode == "a date in its measured record" else "3"
    allowed = permitted_granularities(state, tier)
    defaults = {"next hour": "hour", "today": "day", "tomorrow": "day"}
    options = [g for g in ("sub_hourly", "hour", "day", "week", "month") if allowed[g] is None]
    g = c2.selectbox("Granularity", options, index=options.index(defaults.get(mode, "day")) if defaults.get(mode, "day")
                     in options else 0, key=f"{key}_g_{site_id}", format_func=lambda x: x.replace("_", "-"))
    request = mode
    if mode == "a date":
        try:
            hz = source_horizon(meta)
            lo, hi = _date.fromisoformat(hz["first_date"]), _date.fromisoformat(hz["last_date"])
        except WeatherUnavailable:
            lo, hi = _date.today(), _date.today() + timedelta(days=6)
        d1, d2 = st.columns(2)
        d = d1.date_input("Date (site local)", _date.today() + timedelta(days=1), min_value=lo, max_value=hi,
                          key=f"{key}_d_{site_id}")
        h = d2.number_input("Hour (site local, optional)", 0, 23, value=None, key=f"{key}_h_{site_id}")
        request = {"date": d.isoformat(), **({"hour": int(h)} if h is not None else {})}
    elif mode == "a date in its measured record":
        d1, d2 = st.columns(2)
        d = d1.date_input("Date", _date(2010, 6, 15), min_value=_date(2010, 1, 1), max_value=_date(2010, 12, 31),
                          key=f"{key}_r_{site_id}")
        h = d2.number_input("Hour (optional)", 0, 23, value=None, key=f"{key}_rh_{site_id}")
        request = {"date": d.isoformat(), **({"hour": int(h)} if h is not None else {})}
    level = st.segmented_control("Interval level", ["90 %", "95 %"], default="90 %", required=True,
                                 key=f"{key}_lvl_{site_id}", label_visibility="collapsed") if g in ("day", "week", "month") \
        else "90 %"
    if st.button("Forecast this target", key=f"{key}_go_{site_id}", type="primary"):
        try:
            st.session_state[f"{key}_res_{site_id}"] = forecast_target(site_id, request, g,
                                                                       alpha=0.10 if level == "90 %" else 0.05)
        except WeatherUnavailable as exc:
            ui.error_state("Forecast weather unavailable", str(exc)[:200], "try again later.", glyph="offline")
            return
    res = st.session_state.get(f"{key}_res_{site_id}")
    if res:
        target_result(res)


def forecast_chart(res: dict) -> None:
    """The hours behind a forecast, with the model's own interval as a band where one exists."""
    h = pd.DataFrame(res.get("hourly") or [])
    if h.empty or h["value"].isna().all():
        return
    h["time"] = pd.to_datetime(h["local"])
    band = h["low"].notna().any()
    base = alt.Chart(h).encode(x=alt.X("time:T", title="Site time"))
    layers = []
    if band:
        layers.append(base.mark_area(opacity=0.18, color=token("accent")).encode(
            y=alt.Y("low:Q", title="Forecast power (W)"), y2="high:Q"))
    layers.append(base.mark_line(point=True, strokeWidth=2, color=token("accent")).encode(
        y=alt.Y("value:Q", title="Forecast power (W)"),
        tooltip=[alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("value:Q", format=",.1f", title="forecast (W)")]))
    if h["actual"].notna().any():
        layers.append(base.mark_point(filled=True, size=50, color=token("text")).encode(
            y="actual:Q", tooltip=[alt.Tooltip("actual:Q", format=",.1f", title="measured (W)")]))
    title = "Forecast by hour" + (", 90 % interval band, measured points" if band else "")
    st.altair_chart(alt.layer(*layers).properties(height=280, title=title))


def target_result(res: dict) -> None:
    if res.get("echo"):
        st.html(f'<div class="meta">Resolved: <span class="num">{ui.e(res["echo"])}</span></div>')
    if res.get("refused"):
        r = res["refused"]
        ui.notice(r["reason"], "refused", "refused", {"beyond_horizon": "Beyond the source horizon",
                                                     "granularity": "Not available for this site"}.get(r["kind"],
                                                                                                        "No value"))
        return
    if res.get("a8"):
        ui.notice(res["a8"]["reason"] + ". No forecast was made; a refetch may resolve it.", "refused", "refused",
                  "A8_INPUT_DATA_REJECTED")
        return
    unit = res.get("unit")
    value = fmt.power(res["value"]) if unit == "W" else (f"{res['value']:,.0f} Wh" if fmt.ok(res.get("value")) else fmt.MISSING)
    items = [ui.metric_tile(res.get("label") or "Forecast", value,
                            f"tier {res.get('tier')}")]
    if res.get("interval"):
        lo, hi = res["interval"]
        items.append(ui.metric_tile("Interval", f"{lo:,.0f} – {hi:,.0f} {unit}"))
    if fmt.ok(res.get("actual")):
        items.append(ui.metric_tile("Measured", f"{res['actual']:,.0f} {unit}"))
    ui.tiles(items)
    forecast_chart(res)
    if res.get("a7"):
        ui.notice(res["a7"]["reason"], "refused", "refused", "A7_NO_VALID_INTERVAL")
    if res.get("caveat"):
        ui.note(res["caveat"])
    pv = res.get("provenance")
    if pv:
        from src.site_state import elevation_flag
        st.html('<div class="foot">' + " · ".join(f'<span class="num">{ui.e(x)}</span>' for x in (
            f"tier {res.get('tier')}", "Open-Meteo forecast (GTI, instant)", pv.get("resolution"),
            f"grid cell {pv['grid_lat']:.3f}, {pv['grid_lon']:.3f} ({pv['grid_distance_km']:.1f} km)",
            f"elevation requested {fmt.num(pv.get('requested_elevation_m'), 'irradiance', 'm')} vs grid "
            f"{fmt.num(pv.get('grid_elevation_m'), 'irradiance', 'm')}", f"model {res.get('model')}",
            f"site state {res.get('state')}")) + "</div>")
        flag = elevation_flag(pv.get("requested_elevation_m"), pv.get("grid_elevation_m"))
        if flag:
            ui.notice(flag, "caution", "caution", "Elevation difference")


# --------------------------------------------------------------------------- events and the window summary
def window_panel(site_id: str, df: pd.DataFrame) -> None:
    """A window of the archive: the events a person recorded in it, a form to record one, and the verified summary
    (user-initiated, cached by window). No event is ever created from a residual."""
    from datetime import timedelta

    from app.components import activity as A
    lo, hi = df["target_time_utc"].min().date(), df["target_time_utc"].max().date()
    c1, c2 = st.columns(2)
    start = c1.date_input("Window start", lo, min_value=lo, max_value=hi, key=f"win_s_{site_id}")
    end = c2.date_input("Window end", min(hi, lo + timedelta(days=7)), min_value=lo, max_value=hi, key=f"win_e_{site_id}")
    s_utc, e_utc = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    ev = A.events(site_id, s_utc, e_utc)
    st.markdown(f"**Events recorded in this window:** {len(ev)}")
    if len(ev):
        ui.data_table(ev[["id", "kind", "start_utc", "end_utc", "note", "recorded_by", "recorded_at", "corrects"]],
                      wide=["note"])
    with st.form(f"event_{site_id}", clear_on_submit=True):
        f1, f2, f3 = st.columns(3)
        kind = f1.selectbox("Kind", list(A.EVENT_KINDS) + ["withdrawn"])
        when = f2.date_input("Date", start)
        hours = f3.slider("Hours (UTC)", 0, 24, (8, 12))
        note = st.text_input("What happened")
        who = st.text_input("Recorded by", help="Required: an event names who recorded it")
        corrects = st.number_input("Corrects event id (optional)", min_value=0, step=1, value=0)
        if st.form_submit_button("Record the event"):
            try:
                A.record_event(site_id, pd.Timestamp(when, tz="UTC") + pd.Timedelta(hours=hours[0]),
                               pd.Timestamp(when, tz="UTC") + pd.Timedelta(hours=hours[1]), kind, note, who,
                               corrects=int(corrects) or None)
                st.rerun()
            except ValueError as exc:
                ui.notice(str(exc), "refused", "refused", "Not recorded")
    if st.button("Summarize this window", key=f"sum_{site_id}"):
        from app.components.summary import summarize
        from app.components import agent
        st.session_state[f"summary_{site_id}"] = summarize(site_id, "replay", s_utc, e_utc,
                                                           live=bool(agent.quota().get("key")))
    from app.components import export as X
    prov = X.provenance(site_id, "replay", start, end)
    out = st.session_state.get(f"summary_{site_id}")
    if out:
        if out.get("status") == "no_data":
            ui.empty_state("Nothing to summarize", out["reason"] + ".", "choose another window.")
        else:
            if out.get("from_cache"):
                st.markdown("Stored summary for this window (no quota spent).")
            summary_view(out["answer"])
            st.download_button("Export the summary and its claim ledger (PDF)", X.summary_pdf(out, prov),
                               f"summary_{site_id}_{start}_{end}.pdf", "application/pdf", key=f"pdf_{site_id}")
    g = st.session_state.get(f"agg_{site_id}", "day")
    rows = X.view_rows(site_id, "replay", g, 0.10, start, end)
    st.download_button(f"Export the rows behind the {g} view (CSV)", X.csv_bytes(rows, {**prov, "granularity": g}),
                       f"{site_id}_{g}_{start}_{end}.csv", "text/csv", key=f"csv_{site_id}")
    compare_panel(site_id, start, end)


def compare_panel(site_id: str, start, end) -> None:
    """The selected window against a second one (any site): every number labelled, nothing pooled."""
    from datetime import timedelta

    from app.components.periods import compare
    from src.registry import list_sites
    with st.expander("Compare with another window"):
        c1, c2, c3 = st.columns(3)
        other = c1.selectbox("Site", list_sites(), index=list_sites().index(site_id), key=f"cmp_site_{site_id}")
        s2 = c2.date_input("Start", start + timedelta(days=7), key=f"cmp_s_{site_id}")
        e2 = c3.date_input("End", end + timedelta(days=7), key=f"cmp_e_{site_id}")
        if st.button("Compare", key=f"cmp_go_{site_id}"):
            r = compare({"site_id": site_id, "mode": "replay", "start": pd.Timestamp(start, tz="UTC"),
                         "end": pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)},
                        {"site_id": other, "mode": "replay", "start": pd.Timestamp(s2, tz="UTC"),
                         "end": pd.Timestamp(e2, tz="UTC") + pd.Timedelta(days=1)})
            if r.get("refused"):
                ui.notice(r["refused"], "refused", "refused", "Comparison declined")
                return
            ui.data_table(pd.DataFrame([{"window": "first", **x} for x in r["first"]]
                                       + [{"window": "second", **x} for x in r["second"]]))
            if r["difference"]:
                st.markdown(f"Difference: **{r['difference']['residual_wh']:+,} Wh** ({r['difference']['meaning']}). "
                            f"No interval: {r['difference_interval_reason']}.")
            else:
                st.markdown(r.get("difference_refused", ""))


def summary_view(a: dict) -> None:
    """Every sentence with its verdict badge and evidence, then the claim ledger (the same verification as Ask)."""
    if a.get("status") == "abstained" or not a.get("final_sentences"):
        ui.notice(a.get("abstain_reason") or a.get("missing") or "no verified sentence", "refused", "refused",
                  a.get("abstain_code") or "No verified summary")
    for snt in a.get("final_sentences", []):
        st.markdown(f"{ui.provenance_md('data' if any(i.startswith('Q') for i in snt.get('evidence_ids', [])) else 'doc')} "
                    f"{snt['text']}  `{', '.join(snt.get('evidence_ids', []))}`")
    ledger = [v for att in a.get("attempts", []) for v in att.get("verdicts", [])]
    if ledger:
        st.markdown("**Claim ledger**")
        ui.data_table(pd.DataFrame([{"claim": v["claim"], "type": v["type"], "verdict": v["verdict"],
                                     "evidence": v.get("evidence_id"), "method": v.get("method")} for v in ledger]),
                      wide=["claim"])


def QUESTION_FOR(site_id, start, end) -> str:
    from app.components.summary import QUESTION
    return QUESTION.format(site=site_id, start=start, end=end)
