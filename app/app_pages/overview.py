"""Site-local forecasts with training evidence kept separate from weather uncertainty."""
from datetime import timedelta
from html import escape
from pathlib import Path

import streamlit as st

from app.components import forecast_view as forecasts
from app.components.power_chart import power_chart
from app.components import pipeline, privacy, report_download, sitekey
from src.config import CFG
from src.registry import site_metadata
from src.site_state import VALIDATED, site_state
from src.tomorrow import ForecastRefused
from src.weather import WeatherUnavailable

ART = Path(__file__).parents[1] / "assets" / "solar.png"


def hero(summary=None, label="Solar generation", message="Choose a site"):
    with st.container(key="solar_hero", gap=None):
        st.image(str(ART), width="stretch")
        if summary is None:
            content = f'<div class="gm-energy" style="font-size:clamp(2rem,3.7vw,4.5rem)">{escape(message)}</div>'
        else:
            content = f"""
                <div class="gm-energy">{summary['energy']:,.2f}<small> kWh</small></div>
                <div class="gm-details">
                <div>Peak power<b>{summary['peak']:,.2f} kW</b></div>
                <div>Peak time<b>{summary['time']:%I:%M %p}</b></div></div>"""
        st.html(f'<div class="gm-hero-text"><strong>{escape(label)}</strong>{content}</div>')


def readiness(sid, meta):
    ev = meta.get("validation") or {}
    validated = site_state(sid) == VALIDATED
    text = "Validated" if validated else "Validation pending"
    st.html('<div class="gm-cardhead">Site readiness</div>')
    st.html(f'<span class="{"gm-ok" if validated else "gm-pending"}">{text}</span>')
    n, minimum = ev.get("n_rows"), CFG.VALIDATION_MIN_HELDOUT_ROWS
    if n is not None:
        pct = min(100, int(100 * n / minimum))
        st.html(f'<div class="gm-fig"><span><b>{n:,}</b> paired rows &middot; {minimum:,} required</span><span>{pct}%</span></div>'
                f'<div class="gm-track"><div style="width:{pct}%"></div></div>')
        st.caption(f"{ev.get('n_days', 0)} held-out days · {CFG.VALIDATION_MIN_HELDOUT_DAYS} required")
    else:
        st.caption("No paired validation count recorded.")
    if validated:
        st.caption("Validation covers the site model on measured conditions. Forecast weather adds uncertainty.")
    elif ev.get("failed"):
        st.caption(ev["failed"][0])
    else:
        st.caption("Validation also requires passing the baseline comparisons.")
    st.page_link("app_pages/sites.py", label="View site", icon=":material/arrow_forward:", icon_position="right")


def choose_site():
    st.session_state[pipeline.SITE_KEY] = st.session_state["gm_choose"]


def render():
    if not sitekey.has_selection():
        st.title("Solar overview", anchor=False)
        hero(label="GridMind AI", message="Choose a site")
        left, right = st.columns(2)
        with left, st.container(border=True):
            st.subheader("Open a site", anchor=False)
            st.selectbox("Registered site", pipeline.visible_sites(), index=None, key="gm_choose",
                         placeholder="Select a solar plant", format_func=pipeline.site_option, on_change=choose_site)
            st.page_link("app_pages/sites.py", label="Browse sites", icon=":material/location_on:")
        with right, st.container(border=True):
            st.subheader("Register a new site", anchor=False)
            st.write("Upload your plant measurements to check data quality and prepare a site model.")
            st.page_link("app_pages/data.py", label="Upload measurements", icon=":material/upload_file:")
        return
    sid = sitekey.selected_site()
    meta = site_metadata(sid)
    name = str(meta.get("name") or sid).replace("_", " ")
    if name.lower().startswith("upload ") and "synthetic" in name.lower():
        name = name[7:].strip()
    capacity = meta.get("nameplate_capacity_w") or meta.get("rated_capacity_w")
    cap = f"<span>{capacity/1000:g} kW</span>" if capacity else ""
    tag = "<small>Synthetic site</small>" if "synthetic" in name.lower() or meta.get("synthetic") else ""
    st.html(f'<div class="gm-location"><b>{escape(name)}</b>{cap}{tag}</div>')
    frame = problem = None
    st.session_state.pop(f"gm_export@{sid}", None)
    try:
        meta, today, hour, revision = forecasts.forecast_inputs(sid)
    except ForecastRefused as exc:
        problem = exc
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        with st.container(width="stretch", key="overview_title"):
            st.title("Solar overview", anchor=False)
        if not problem:
            dates = [today + timedelta(days=i) for i in range(1, 4)]
            day = st.selectbox("Forecast date", dates, key=f"gm_day_{sid}_{today}", width=211,
                               format_func=lambda d: d.strftime("%d %b %Y") + (" (Tomorrow)" if d == dates[0] else ""),
                               label_visibility="collapsed")
        with st.container(key="gm_export", width=108):
            export = st.empty()
    if problem is None:
        try:
            frame = forecasts._forecast(sid, hour, str(day), revision)
        except (ForecastRefused, WeatherUnavailable) as exc:
            problem = exc
    if problem is not None:
        hero(label="Power forecast", message="Forecast unavailable")
        if isinstance(problem, ForecastRefused):
            st.warning(problem.reason)
        elif not privacy.handle(problem, f"overview_{sid}"):
            st.warning(str(problem))
            st.button("Retry weather request", icon=":material/refresh:")
        readiness(sid, meta)
        return
    from app.components import verification
    verification.persist(verification.save_day, sid, frame)
    st.session_state[f"gm_export@{sid}"] = (revision, frame)
    with export.popover("Export", icon=":material/download:", width="stretch"):
        st.caption(f"Power forecast · {day:%d %b %Y}")
        report_download.report_download_buttons("forecast", sid, opts={"mode": "Forecast", "forecast": frame},
                                                slot=st.container())
    summary = forecasts.totals(frame)
    title = "Tomorrow’s generation" if day == dates[0] else f"Generation on {day:%d %b}"
    if summary and summary["missing"]:
        title = "Partial generation estimate"
    hero(summary, title, "No daylight estimate")
    if summary and summary["missing"]:
        st.warning(f"{summary['missing']} time slots excluded. Energy and peak cover available predictions only.")
    left, right = st.columns([2.1, 1], gap="medium")
    with left, st.container(border=True, key="powerplot"):
        st.html('<div class="gm-cardhead">Power forecast<small class="gm-legend"><i class="gm-line"></i>'
                'Forecast<i class="gm-band"></i>Model interval</small></div>')
        if summary:
            st.altair_chart(power_chart(frame), width="stretch", theme=None)
        else:
            st.info("No usable daytime predictions. See hourly details for the reasons.")
    with right, st.container(border=True, key="readiness"):
        readiness(sid, meta)
    st.caption(f"{frame.attrs['timezone']} · Open-Meteo · The interval excludes weather forecast error.")
    with st.expander("Hourly details and weather source", on_change="rerun") as details:
        if details.open:
            st.caption(frame.weather_source.iloc[0])
            st.dataframe(frame, hide_index=True, width="stretch")


render()
