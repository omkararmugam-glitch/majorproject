"""Forecast page with a generation chart, hourly table and weather details.

One table: timestamp, weather tier, irradiance, ambient, cell (derived), predicted W, interval, status. No actual
column, no residual and no expected-error figure: tomorrow has not happened, and Tier 3 error has never been
measured on this project's data. The header says FORECAST and names the day, the zone, the step and the source.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import schedule as S
from app.components import ui, weather_retry


@st.cache_data(show_spinner="Fetching forecast weather and predicting…", ttl=3600, max_entries=32)
def _forecast(site_id: str, hour: str, day: str, revision: tuple) -> pd.DataFrame:
    from src.tomorrow import forecast_day
    from src.ingestion.train import current_version
    result = forecast_day(site_id, day=pd.Timestamp(day).date())
    result.attrs["issued_version"] = str(current_version(site_id))
    return result


COLUMNS = [{"key": "time", "label": "Timestamp"}, {"key": "tier", "label": "Weather tier"},
           {"key": "irr", "label": "Irradiance W/m²", "num": True}, {"key": "amb", "label": "Ambient °C", "num": True},
           {"key": "cell", "label": "Cell °C *", "num": True, "help": "derived from the forecast weather"},
           {"key": "pred", "label": "Predicted W", "num": True},
           {"key": "int", "label": "Interval (model, given the weather)", "num": True,
            "help": "the model's own split-conformal interval; forecast-weather error is not in it"},
           {"key": "status", "label": "Status"}]


def rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict("records"):
        lo, hi = r["interval_low"], r["interval_high"]
        out.append({"status": r["status"], "cells": {
            "time": {"text": pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")},
            "tier": {"text": r["weather_tier"], "tip": r["weather_source"]},
            "irr": {"text": S._num(r["irradiance_w_m2"], 0)}, "amb": {"text": S._num(r["ambient_temp_c"])},
            "cell": {"text": S._num(r["cell_temp_c"]) + " *"},
            "pred": {"text": "" if r["predicted_power_w"] is None or pd.isna(r["predicted_power_w"])
                     else S._num(r["predicted_power_w"]), "tip": r["note"]},
            "int": {"text": "" if lo is None or pd.isna(lo) else f"{S._num(lo)} – {S._num(hi)}"},
            "status": {"text": r["status"], "tip": r["note"]}}})
    return out


def weather_impact(site_id: str, meta: dict, today) -> str:
    """Estimate daily weather sensitivity separately from the model's hourly conformal bounds."""
    from src.month_ahead import energy_model, skill
    result = skill(energy_model(site_id, meta), meta, today)
    one = result.get(1)
    if not one:
        return "Too few complete archived day-ahead forecasts to estimate weather impact."
    return (f"Day-ahead weather impact on daily energy: {one['sigma_wh'] / 1000:,.2f} kWh RMS difference "
            f"over {one['n_days']} complete days in {result['window'][0]} to {result['window'][1]}. "
            "This compares the same model with archived day-ahead weather and ERA5 reanalysis. "
            "It does not measure error against actual power or change the hourly intervals.")


def forecast_inputs(site_id: str):
    """Common site-local clock and cache identity for Overview and Forecast."""
    from src.registry import site_metadata
    from src.site_state import has_geographic_coordinates
    from src.tomorrow import site_zone
    now = pd.Timestamp.now(tz="UTC")
    meta = site_metadata(site_id)
    zone = site_zone(meta)[0] if has_geographic_coordinates(meta) else "UTC"
    return meta, now.tz_convert(zone).date(), now.floor("h").isoformat(), model_revision(site_id)


def model_revision(site_id):
    from src.registry import site_dir
    folder = site_dir(site_id)
    files = ("site.json", "conditional_env.joblib", "conditional_env.json", "clean_dataset.parquet",
             "fitted_parameters.json")
    return tuple(p.stat().st_mtime_ns if p.exists() else None for p in (folder / f for f in files))


def totals(df):
    """Never turn missing daytime predictions into zero production."""
    valid = df["predicted_power_w"].notna()
    daylight = valid & df["status"].ne("night")
    if not daylight.any():
        return None
    peak = df.loc[df.loc[daylight, "predicted_power_w"].idxmax()]
    return {"energy": float(df.loc[valid, "predicted_power_w"].sum()) * df.attrs["step_minutes"] / 60000,
            "peak": float(peak["predicted_power_w"]) / 1000, "time": pd.Timestamp(peak["timestamp"]),
            "missing": int((~valid).sum())}


def render(site_id: str, *, location_key: str | None = None) -> None:
    from datetime import timedelta
    from src.tomorrow import ForecastRefused
    from src.weather import WeatherUnavailable
    st.session_state.pop(f"gm_export@{site_id}", None)
    st.session_state.pop(f"fc_forecast@{site_id}", None)
    st.session_state.pop(f"fc_refused@{site_id}", None)
    try:
        meta, today, hour, revision = forecast_inputs(site_id)
        retry_key = ("forecast", site_id, hour, str(today + timedelta(days=1)), revision)
        df = weather_retry.call(retry_key, _forecast, site_id, hour, str(today + timedelta(days=1)), revision)
    except ForecastRefused as exc:
        st.session_state[f"fc_refused@{site_id}"] = {"kind": exc.kind, "reason": exc.reason}
        ui.notice(exc.reason, "refused", "refused", "No forecast for tomorrow")
        if exc.kind in ("no_coordinates", "no_timezone", "geometry"):
            if location_key:
                st.button("Open location settings", on_click=st.session_state.update,
                          args=({location_key: "Location"},))
            else:
                st.page_link("app_pages/sites.py", label="Confirm the location on Sites")
        return
    except WeatherUnavailable as exc:
        st.session_state[f"fc_refused@{site_id}"] = {"kind": "weather", "reason": str(exc)}
        from app.components.privacy import handle
        if handle(exc, f"tomorrow_{site_id}"):
            return
        ui.error_state("Forecast weather unavailable", f"{type(exc).__name__}: {exc}",
                       "check your connection and retry. The site is unchanged.", glyph="offline")
        weather_retry.button(retry_key, f"retry_weather_{site_id}")
        return
    from app.components import verification
    verification.persist(verification.save_day, site_id, df)
    st.session_state[f"gm_export@{site_id}"] = (revision, df)
    st.session_state[f"fc_forecast@{site_id}"] = df
    _details(site_id, df, meta, today, revision)


@st.fragment
def _details(site_id, df, meta, today, revision):
    """Switch between table and chart without replaying the full Streamlit script."""
    a = df.attrs
    impact_key = f"weather_impact@{site_id}"
    stamp = (a["day"], revision)
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="stretch", gap=None, key="forecast_date_heading"):
            st.subheader(f"Tomorrow, {pd.Timestamp(a['day']):%d %b %Y}", anchor=False)
            st.caption(f"{a['timezone']}  /  {a['step_minutes']} minute intervals")
        view = st.segmented_control("Forecast detail", ["Chart", "Table", "Weather"], default="Chart",
                                    required=True, label_visibility="collapsed", key=f"fc_detail_{site_id}")
    if view == "Weather":
        if st.button("Estimate weather impact from archived forecasts", key=f"weather_history@{site_id}"):
            from src.month_ahead import MonthRefused
            from src.weather import WeatherUnavailable
            try:
                with st.spinner("Comparing previous forecasts with archived weather..."):
                    note = weather_impact(site_id, meta, today)
                st.session_state[impact_key] = (stamp, note)
            except (MonthRefused, WeatherUnavailable, ValueError, KeyError) as exc:
                st.session_state.pop(impact_key, None)
                st.warning(f"Weather comparison unavailable. The hourly forecast is unchanged. {exc}")
    cached = st.session_state.get(impact_key)
    if cached and cached[0] == stamp:
        a["weather_note"] = cached[1]
        if view == "Weather":
            st.info(cached[1])
    if view == "Weather":
        st.write(df.weather_source.iloc[0])
        st.caption(a["step_why"])
        st.caption(a["interval_note"])
        with st.expander("Panel orientation check"):
            st.json(a.get("azimuth_check") or {}, expanded=True)
        return
    summary = totals(df)
    if summary:
        with st.container(key="forecast_metrics"):
            a1, a2, a3 = st.columns(3, border=True)
        a1.metric("Partial energy" if summary["missing"] else "Energy", f"{summary['energy']:,.2f} kWh")
        a2.metric("Peak power", f"{summary['peak']:,.2f} kW")
        a3.metric("Peak time", summary["time"].strftime("%I:%M %p"))
        if summary["missing"]:
            st.warning(f"{summary['missing']} time slots excluded. Energy and peak cover available rows only.")
    else:
        st.warning("No usable daylight predictions. Daily energy is unavailable.")
    if view == "Chart":
        if summary:
            from app.components.power_chart import power_chart
            with st.container(border=True):
                st.altair_chart(power_chart(df), width="stretch", theme=None)
                st.caption("Power in kW at site time. The model interval excludes weather forecast error.")
    else:
        S.table(COLUMNS, rows(df), f"fc_tomorrow_table@{site_id}", None)
        st.caption(" / ".join(f"{k} {v}" for k, v in df.status.value_counts().items()))
