"""A rolling projection independent of Forecast's calendar-day report."""
import pandas as pd
import streamlit as st
from app.components import weather_retry

from src.site_outlook import HOUR, WINDOWS, apply_weather, buckets, first_hour, profile, seasonal, details, daily_rows


@st.cache_data(show_spinner=False, max_entries=32, ttl=3600)
def _local(sid, start, revision, blend=False):
    from src.registry import site_metadata
    from src.site_data import load_site_clean

    from app.components.verification import extend_hourly_record

    record = extend_hourly_record(sid, load_site_clean(sid), start, as_of=pd.Timestamp.now(tz="UTC"))
    return profile(record, site_metadata(sid), start, blend=blend)


@st.cache_data(show_spinner=False, max_entries=32, ttl=3600)
def _weather(sid, start, revision):
    from src.month_ahead import energy_model, _variables
    from src.weather.client import fetch
    from src.registry import site_metadata

    meta = site_metadata(sid)
    model = energy_model(sid, meta)
    utc = start.tz_convert("UTC")
    wx = fetch("forecast", meta["latitude"], meta["longitude"], utc.date(), (utc + 168 * HOUR).ceil("h").date(),
                averaging="instant", capture=True, variables=(*_variables(model), "cloud_cover"),
                tilt=model.tilt if model.irradiance == "gti" else None,
                azimuth_pvlib=model.azimuth if model.irradiance == "gti" else None,
                issue_hour=(utc - HOUR).floor("h"))
    result, _ = _local(sid, start, revision)
    apply_weather(result, model, wx)
    result.attrs["irradiance"] = model.irradiance.upper()
    result.attrs["weather_snapshot"] = wx.attrs.get("weather_snapshot")
    return result


@st.cache_data(show_spinner=False, ttl=86400, max_entries=12)
def _climate(sid, year, revision):
    from src.registry import site_metadata
    from src.month_ahead import archive_daily, energy_model
    meta = site_metadata(sid)
    return archive_daily(energy_model(sid, meta), meta, (year - 5, year - 1))


def _allowed(service, meta):
    from src import privacy
    from src.weather.client import ENDPOINTS
    mode = privacy.mode()
    return mode == "always" or (mode == "ask" and privacy.granted(
        privacy.host_of(ENDPOINTS[service]), meta["latitude"], meta["longitude"]))


@st.fragment(run_every="60s")
def render(sid):
    from app.components.forecast_view import model_revision
    from src.month_ahead import MonthRefused
    from src.registry import has_model, site_metadata
    from src.tomorrow import ForecastRefused, site_zone
    from src.weather import WeatherUnavailable

    try:
        from app.components import activity, verification
        import sqlite3
        meta = site_metadata(sid)
        zone, label = site_zone(meta)
        start = first_hour(pd.Timestamp.now(tz="UTC"), zone)
        model_stamp = model_revision(sid)
        with activity.connection() as con:
            stamp = con.execute("SELECT COUNT(*),MAX(attached) FROM verified_readings WHERE site=? AND unit='W'",
                                (sid,)).fetchone()
        revision = (model_stamp, str(activity.db_path()), tuple(stamp))
        left, right = st.columns([3, 2])
        window = left.segmented_control("Prediction window", list(WINDOWS), default="Hours", required=True,
                                        key=f"outlook_window_{sid}", label_visibility="collapsed")
        weather = right.toggle("Use forecast weather for week 1", value=_allowed("forecast", meta),
                               key=f"outlook_weather_{sid}",
                               disabled=not has_model("conditional_env", sid))
        blend = False
        if not weather:
            blend = st.checkbox("Blend recent production for the next 24 hours (experimental)",
                                key=f"outlook_blend_{sid}",
                                help="Uses yesterday and the past week's median at each hour. "
                                     "Results vary by site. Turn off to use the original estimates.")
        frame, last = _local(sid, start, revision, blend=blend)
    except ForecastRefused as exc:
        st.warning(exc.reason)
        return
    except FileNotFoundError:
        st.info("Upload this site's power history in Data Hub to enable rolling predictions.")
        return
    except (ValueError, sqlite3.Error) as exc:
        st.warning(str(exc))
        return

    if frame.attrs.get("low_output_days") == 3:
        st.warning("Very low daytime readings for three complete days. Check the meter record before "
                   "relying on this outlook. Readings alone cannot identify the cause.")
    if blend and not frame.source.eq("Recent production blend").any():
        st.caption("No eligible hours. Using the original estimates. Check for recent readings.")
        blend = False
    if weather:
        try:
            with st.spinner("Updating the first week with forecast weather..."):
                retry_key = ("outlook", sid, start, revision)
                frame = weather_retry.call(retry_key, _weather, sid, start, revision)
        except WeatherUnavailable as exc:
            from app.components.privacy import handle
            if not handle(exc, f"outlook_{sid}"):
                st.warning("Weather unavailable. All estimates use the local production profile.")
                weather_retry.button(retry_key, f"outlook_retry_{sid}")
        except MonthRefused as exc:
            st.warning(f"{exc.reason} Using the local production profile.")
    if (weather and frame.weather.any() and _allowed("reanalysis", meta)
            and has_model("conditional_env", sid) and st.checkbox(
                "Use five years of seasonal weather for days 8 to 30",
                key=f"outlook_history_{sid}", help="Optional download. The first load may take longer.")):
        try:
            with st.spinner("Loading five years of seasonal weather..."):
                archive = weather_retry.call(("climate", sid, start.year, model_stamp),
                                             _climate, sid, start.year, model_stamp)
            tail = frame.iloc[168:].copy()
            seasonal(tail, archive)
            frame.iloc[168:] = tail
            frame.attrs["climate"] = tail.attrs["climate"]
        except (WeatherUnavailable, MonthRefused):
            st.caption("Seasonal archive unavailable. Longer estimates use site history.")
    n, size = WINDOWS[window]
    if frame.weather.any():
        st.caption("Weather estimates use the average power over each forecast hour.")
    stamp_key = f"outlook_saved_{sid}"
    identity = (revision, start, blend, bool(frame.weather.any()), frame.attrs["climate"])
    if st.session_state.get(stamp_key) != identity:
        try:
            version = str(meta.get("current_version") or "unknown")
            if frame.weather.any():
                version += "+hourly-v2"
                if frame.attrs["climate"] == "ERA5 seasonal history":
                    version += "+seasonal"
            verification.save_outlook(sid, frame, version + "+recent-v1" if blend else version)
            st.session_state[stamp_key] = identity
        except (sqlite3.Error, OSError) as exc:
            st.warning(f"Forecast available but could not be saved for comparison. {exc}")
    data = buckets(frame, window)
    spans = {"Hours": "Next 24 hours", "Days": "Next 7 days", "Weeks": "Next 4 weeks", "Month": "Next 30 days"}
    st.caption(f"{start:%d %b %Y %H:%M} to {start + n * HOUR:%d %b %Y %H:%M} · {label} · "
               "Moves forward hourly while open")
    a, b, c = st.columns(3)
    a.metric(spans[window], f"{data['kWh'].sum():,.2f} kWh")
    b.metric("Peak hourly average", f"{frame.iloc[:n]['kWh'].max():,.2f} kW")
    c.metric("Weather-based hours", f"{int(data['Weather hours'].sum())} / {n}")
    fmt = "%H:%M" if size == 1 else "%d %b"
    labels = data.index.strftime(fmt)
    if labels.has_duplicates:
        labels = data.index.strftime("%d %b %H:%M %z")
    st.bar_chart(data.set_axis(labels)[["kWh"]], sort=False, height=250,
                 x_label={1: "Hour", 24: "Day starting", 168: "Week starting"}[size], y_label="Predicted kWh")
    selected = frame.iloc[:n]
    if selected.low.notna().all():
        st.caption(f"Low to high scenario \u00b7 {selected.low.sum():,.2f} to {selected.high.sum():,.2f} kWh. "
                   "Experimental spread from historical variation and cloud cover, without calibrated coverage.")
    else:
        st.caption("Insufficient complete days for a full scenario range.")
    st.caption(f"{frame.attrs['climate']} \u00b7 Last production input {last:%d %b %Y %H:%M}. "
               "Each day spans 24 hours from the displayed start. Predictions refresh hourly while open.")
    if start - last > 7 * 24 * HOUR:
        st.warning("Production data is over a week old. Add readings under Verification.")
    if weather and not frame.weather.any():
        st.caption("No usable forecast weather. All estimates use site history.")
    if frame.weather.any():
        st.caption("Weather uses all-sky irradiance, air temperature and wind. Cloud cover informs the "
                   "scenario range. After 48 hours the site profile gets increasing weight.")
    st.caption("To check accuracy, upload measured generation in Verification > Add readings.")
    from reports.outlook import prediction_pdf
    export, csv = st.columns(2)
    export.download_button("Prediction PDF \u00b7 all windows", lambda: prediction_pdf(sid, frame),
                           f"{sid}_predictions.pdf", "application/pdf", on_click="ignore")
    csv.download_button("All 720 hours \u00b7 CSV", lambda: details(frame).to_csv().encode(),
                        f"{sid}_720_hours.csv", "text/csv", on_click="ignore")
    st.subheader("Generation breakdown", anchor=False)
    summary = data.reset_index()
    summary["Starting"] = summary["Starting"].dt.strftime("%d %b %Y %H:%M %z")
    st.dataframe(summary, hide_index=True, height="auto")
    if size > 1:
        if window == "Weeks":
            st.markdown("**All 28 days**")
            days = daily_rows(frame).iloc[:28].reset_index()
            days["Starting"] = days["Starting"].dt.strftime("%d %b %Y %H:%M %z")
            st.dataframe(days, hide_index=True)
        st.markdown(f"**All {n} hours**")
    else:
        st.markdown("**Hourly weather and power**")
    hourly = details(selected).reset_index()
    hourly["Hour starting"] = hourly["Hour starting"].dt.strftime("%d %b %Y %H:%M %z")
    if size > 1:
        options = ["All hours"] + [f"Day {i+1} | {t:%d %b %H:%M}" for i, t in enumerate(selected.index[::24])]
        choice = st.selectbox("Hourly detail", options, key=f"hourly_{sid}_{window}")
        if choice in options[1:]:
            day = options.index(choice)
            hourly = hourly[hourly.Day == day]
            st.bar_chart(hourly, x="Hour starting", y="Average kW", sort=False, height=200)
    st.dataframe(hourly, hide_index=True, height=450)
    st.download_button(f"Download {window.lower()} breakdown", data.to_csv(index=True),
                       f"{sid}_{window}.csv", "text/csv", on_click="ignore")
