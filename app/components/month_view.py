"""Forecast page, Month mode: the next month as a ladder (src.month_ahead). The rungs are drawn differently and the
crossover is marked: forecast days solid with their band, climatology days lighter and dashed with the wider band,
and a rule at the first climatology day saying why it is there.

One line beneath gives the total with its composition by rung; the sigma components, each with its origin, sit in
the expander under it. No number here is shown without the rung it came from.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components import ui
from app.theme import token


def _span(days) -> str:
    return "" if not days else (f"day {days[0]}" if days[0] == days[1] else f"days {days[0]}–{days[1]}")


def summary_line(res: dict) -> str:
    """The total, always with its composition by rung."""
    parts = " · ".join(f"{_span(c['days'])} from {c['label']} {c['wh'] / 1000:,.0f} kWh" for c in res["composition"])
    return (f"Next {res['n_days']} days: {res['p50_wh'] / 1000:,.0f} kWh  ({parts})  ·  P50 "
            f"{res['p50_wh'] / 1000:,.0f} kWh · P90 {res['p90_wh'] / 1000:,.0f} kWh · P99 {res['p99_wh'] / 1000:,.0f} kWh")


def crossover_label(res: dict) -> str:
    c = res.get("crossover")
    return "" if not c else f"{c['day']} (day {c['lead']}) · {c['reason']}"


def chart_frame(res: dict) -> pd.DataFrame:
    d = res["days"].copy()
    d["time"] = pd.to_datetime(d["day"])
    d["regime"] = d["rung"].map({"forecast": "forecast weather", "forecast_late": "forecast weather",
                                 "climatology": "climatology"})
    for c in ("p50_wh", "p10_wh", "p90_high_wh", "sigma_wh"):
        d[c.replace("_wh", "_kwh")] = d[c] / 1000.0
    return d


def chart(res: dict) -> alt.LayerChart:
    d = chart_frame(res)
    accent, muted = token("accent"), token("text_muted")
    x = alt.X("time:T", title="Site date", axis=alt.Axis(format="%d %b"))
    tip = [alt.Tooltip("time:T", format="%Y-%m-%d", title="day"), alt.Tooltip("rung_label:N", title="rung"),
           alt.Tooltip("p50_kwh:Q", format=",.1f", title="P50 (kWh)"),
           alt.Tooltip("p10_kwh:Q", format=",.1f", title="P10 (kWh)"),
           alt.Tooltip("p90_high_kwh:Q", format=",.1f", title="P90 upper (kWh)"),
           alt.Tooltip("sigma_weather_from:N", title="weather sigma")]
    y = alt.Y("p50_kwh:Q", title="Energy per day (kWh)")
    fc, cl = d[d["regime"] == "forecast weather"], d[d["regime"] == "climatology"]
    layers = []
    if len(fc):
        b = alt.Chart(fc).encode(x=x)
        layers += [b.mark_area(opacity=0.25, color=accent).encode(y=alt.Y("p10_kwh:Q", title="Energy per day (kWh)"),
                                                                   y2="p90_high_kwh:Q"),
                   b.mark_line(point=True, strokeWidth=2, color=accent).encode(y=y, tooltip=tip)]
    if len(cl):
        b = alt.Chart(cl).encode(x=x)
        layers += [b.mark_area(opacity=0.10, color=muted).encode(y=alt.Y("p10_kwh:Q", title="Energy per day (kWh)"),
                                                                  y2="p90_high_kwh:Q"),
                   b.mark_line(point=alt.OverlayMarkDef(filled=False), strokeDash=[5, 4], strokeWidth=1.5,
                               color=muted).encode(y=y, tooltip=tip)]
    if res.get("crossover"):
        at = pd.DataFrame({"time": [pd.Timestamp(res["crossover"]["day"]) - pd.Timedelta(hours=12)],
                           "label": [crossover_label(res)]})
        r = alt.Chart(at).encode(x="time:T")
        layers += [r.mark_rule(strokeDash=[2, 2], color=token("text")),
                   r.mark_text(align="left", baseline="top", dx=4, dy=4, color=token("text"), fontSize=11).encode(
                       text="label:N", y=alt.value(0))]
    return alt.layer(*layers).properties(height=300, title="Next month by day: P50 and P10–P90 band, by rung")


def sigma_table(res: dict) -> pd.DataFrame:
    rows = [{"component": c["name"], "days": _span(c["days"]), "sigma (kWh)": round(c["wh"] / 1000, 1),
             "share of variance": f"{(c['wh'] / res['sigma_wh']) ** 2:.0%}" if res["sigma_wh"] else "",
             "where it comes from": c["origin"]} for c in res["sigma_components"]]
    rows.append({"component": "sigma_total (root-sum-of-squares)", "days": _span((1, res["n_days"])),
                 "sigma (kWh)": round(res["sigma_wh"] / 1000, 1), "share of variance": "100%",
                 "where it comes from": "sqrt of the sum of the squares above; P90 = P50 − 1.2816 σ, "
                                        "P99 = P50 − 2.3263 σ"})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Reading the forecast and the climatology…", ttl=3600)
def _month(site_id: str, n_days: int, hour: str, version: str) -> dict:
    from src.month_ahead import month
    result = month(site_id, n_days)
    result["issued_version"] = version
    return result


def render(site_id: str) -> None:
    from src.month_ahead import HORIZON_MAX_DAYS, MonthRefused
    from src.weather import WeatherUnavailable
    n = st.slider("Days ahead", 7, HORIZON_MAX_DAYS, 30, key=f"fc_month_days@{site_id}")
    try:
        from src.ingestion.train import current_version
        res = _month(site_id, int(n), pd.Timestamp.now(tz="UTC").floor("h").isoformat(), str(current_version(site_id)))
    except MonthRefused as exc:
        ui.notice(exc.reason, "refused", "refused", "Month view unavailable")
        return
    except WeatherUnavailable as exc:
        from app.components.privacy import handle
        if handle(exc, f"month_{site_id}"):
            return
        ui.error_state("Weather unavailable", f"{type(exc).__name__}: {exc}",
                       "try again later. Nothing was forecast or logged; the site is unchanged.", glyph="offline")
        return
    from app.components import verification
    from src.registry import site_metadata
    from src.tomorrow import ForecastRefused, site_zone
    try:
        verification.persist(verification.save_month, site_id, res, site_zone(site_metadata(site_id))[0])
    except ForecastRefused:
        st.warning("Month estimates could not be archived without a confirmed time zone.")
    st.html(f'<div class="card card-caution"><h4>{ui.icon("info")}MONTH · forecast weather while the source '
            f"serves it, climatology after</h4><p class=\"meta\">Issued {ui.e(res['issued_utc'])} UTC · site day "
            f"{ui.e(res['today_local'])} · climatology {res['years'][0]}–{res['years'][1]} "
            f"({res['n_years']} years)</p></div>")
    st.altair_chart(chart(res), width="stretch")
    st.html(f'<div class="foot num">{ui.e(summary_line(res))}</div>')
    with st.expander("Where the uncertainty comes from"):
        st.dataframe(sigma_table(res), hide_index=True, width="stretch")
        iv = res["interannual"]
        if iv.get("cv") is not None:
            st.html(f'<p class="meta">Interannual variability, measured: {iv["cv"]:.1%} (σ {iv["sd_wh"] / 1000:,.0f} '
                    f"kWh on a mean of {iv['mean_wh'] / 1000:,.0f} kWh), {ui.e(iv['what'])}, "
                    f"{res['years'][0]}–{res['years'][1]}.</p>")
