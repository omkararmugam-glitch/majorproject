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
    st.caption("Country, then search, then pick. The coordinates, elevation and timezone the geocoding API returns "
               "are stored; a state or district name is never used as the location.")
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
    if meta.get("assumed"):
        ui.note("Assumed, not entered: " + ", ".join(meta["assumed"]))


# --------------------------------------------------------------------------- live card (remote sites)
def live_view(site_id: str) -> None:
    from app.components.scheduler import SystemClock, run
    from src.registry import site_metadata
    from src.site_state import permitted, site_state
    from src.weather import WeatherUnavailable
    meta, state = site_metadata(site_id), site_state(site_id)
    st.html('<div class="ui-row">' + state_badge(state) + f'<span>{ui.e(meta.get("label") or site_id)}</span></div>')
    perm = permitted(state, "3", 60, remote=True)
    for n in perm.notes:
        ui.note(n)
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
    ui.note("No expected error and no interval: this site has no measured power, so neither exists. Live forecasts "
            "never receive an actual.")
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
    st.caption("Replay over the measured record: every forecast was issued with the clock walking 2010, and each "
               "actual was attached once its target passed. Not live, not real-time.")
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
                                    "predicted (W)": show["predicted_w"],
                                    "interval": [fmt.interval(lo, hi) for lo, hi in zip(show["interval_low"], show["interval_high"])],
                                    "actual (W)": show["actual_w"], "residual pred − actual (W)": show["residual_w"],
                                    "model": show["model_name"]}),
                      formats={"predicted (W)": "power", "actual (W)": "power",
                               "residual pred − actual (W)": lambda v: f"{v:+.1f}"}, max_height=420)
        ui.note("60-min horizon; the newest 500 rows. Hourly intervals are the model's own (90 %).")
    else:
        if a["a7"]:
            ui.notice(a["a7"]["reason"], "refused", "refused", f"A7_NO_VALID_INTERVAL for {AG.ADJ[g]} totals at {level}")
        ui.data_table(pd.DataFrame({
            g: rows["period"].dt.strftime("%Y-%m-%d" if g != "month" else "%Y-%m"), "paired hours": rows["hours"],
            "predicted (Wh)": rows["predicted_wh"], "actual (Wh)": rows["actual_wh"],
            "residual pred − actual (Wh)": rows["residual_wh"],
            "interval (Wh)": [fmt.MISSING if pd.isna(lo) else f"{lo:,.0f} – {hi:,.0f}"
                              for lo, hi in zip(rows["interval_low_wh"], rows["interval_high_wh"])]}),
            formats={"paired hours": "count", "predicted (Wh)": lambda v: f"{v:,.0f}", "actual (Wh)": lambda v: f"{v:,.0f}",
                     "residual pred − actual (Wh)": lambda v: f"{v:+,.0f}"}, max_height=420)
        ui.note(AG.CAVEAT)
        ui.note(f"Interval: split conformal on {AG.ADJ[g]} residuals, leave-one-{g}-out, {a.get('n_calibration')} calibration "
                f"{g}s. Hourly bounds are never summed.")
        if g == "week":
            residual_chart(rows)
    provenance(df.iloc[-1], meta, state)


def residual_chart(rows: pd.DataFrame) -> None:
    """The weekly residual series with its aggregate interval. Shown, not acted on: no detection, no alerting."""
    d = rows.assign(week=rows["period"], low=rows["interval_low_wh"] - rows["predicted_wh"],
                    high=rows["interval_high_wh"] - rows["predicted_wh"])
    base = alt.Chart(d).encode(x=alt.X("week:T", title="Week"))
    layers = [alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=token("text_muted")).encode(y="y:Q")]
    if d["low"].notna().any():
        layers.append(base.mark_area(opacity=0.15, color=token("accent")).encode(y="low:Q", y2="high:Q"))
    layers.append(base.mark_line(point=True, color=token("prov_model")).encode(
        y=alt.Y("residual_wh:Q", title="Residual, predicted − actual (Wh)"),
        tooltip=[alt.Tooltip("week:T"), alt.Tooltip("residual_wh:Q", format="+,.0f")]))
    st.altair_chart(alt.layer(*layers).properties(height=240))
    ui.note("A sustained positive residual means the plant produced less than its healthy-trained baseline; it is "
            "shown, not acted on. The band is the weekly interval centred on zero.")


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
    is_hit = site_id == CFG.DEFAULT_SITE_ID
    modes = ["next hour", "today", "tomorrow", "a date"] + (["a date in the 2010 record"] if is_hit else [])
    c1, c2 = st.columns([3, 2])
    mode = c1.segmented_control("Target", modes, default="tomorrow", required=True, key=f"{key}_mode_{site_id}",
                                label_visibility="collapsed")
    tier = "1" if mode == "a date in the 2010 record" else "3"
    allowed = permitted_granularities(state, tier)
    defaults = {"next hour": "hour", "today": "day", "tomorrow": "day"}
    options = [g for g in ("sub_hourly", "hour", "day", "week", "month") if allowed[g] is None]
    absent = {g: why for g, why in allowed.items() if why}
    g = c2.selectbox("Granularity", options, index=options.index(defaults.get(mode, "day")) if defaults.get(mode, "day")
                     in options else 0, key=f"{key}_g_{site_id}", format_func=lambda x: x.replace("_", "-"))
    if absent:
        ui.note("Not offered here: " + "; ".join(f"{k.replace('_', '-')} ({v.split(':')[0] if ':' in v else v})"
                                                for k, v in absent.items()))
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
        st.caption(f"The forecast source serves {lo} to {hi} for this site (queried).")
    elif mode == "a date in the 2010 record":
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
        ui.notice(res["a8"]["reason"] + ". Nothing was predicted; a refetch may resolve it.", "refused", "refused",
                  "A8_INPUT_DATA_REJECTED")
        if res.get("fault_injected"):
            ui.note("Demonstration: a fault was injected into the weather before cleaning.")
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
    elif not res.get("interval") and res.get("interval_absent_reason"):
        ui.note(res["interval_absent_reason"])
    if res.get("interval_basis"):
        ui.note(res["interval_basis"])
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
    if res.get("assumed"):
        ui.note("Assumed, not entered: " + ", ".join(res["assumed"]))
