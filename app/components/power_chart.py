"""Shared site-local generation plot for Forecast and Overview."""
import altair as alt
import pandas as pd

from app.theme import SOLAR_CHART as COLORS


def power_chart(frame):
    daylight = [i for i, status in enumerate(frame.status) if status != "night"]
    data = frame.iloc[max(0, daylight[0]-1):daylight[-1]+2].copy() if daylight else frame.copy()
    data["time"] = [pd.Timestamp(x).strftime("%H:%M") for x in data.timestamp]
    data["step"] = range(len(data))
    for col in ("predicted_power_w", "interval_low", "interval_high"):
        data[col] = data[col] / 1000
    # Preserve holes in both the line and the interval when the model abstains.
    data["segment"] = data.predicted_power_w.isna().cumsum()
    data["band"] = data.interval_low.isna().cumsum()
    valid = data.dropna(subset=["predicted_power_w"])
    peak = valid.loc[[valid.predicted_power_w.idxmax()]].copy()
    peak["label"] = peak.predicted_power_w.map(lambda x: f"{x:,.2f} kW")
    labels = data.time.tolist()
    stride = max(1, round(len(data) / 9))
    x = alt.X("step:Q", title=None, scale=alt.Scale(domain=[0, len(data)-1], nice=False),
              axis=alt.Axis(values=list(range(0, len(data), stride)), grid=False,
                            labelExpr=f"{labels!r}[datum.value]", labelOverlap="greedy"))
    y = alt.Y("predicted_power_w:Q", title="Power (kW)", scale=alt.Scale(zero=True, padding=18))
    base = alt.Chart(valid).encode(x=x, y=y, detail="segment:N")
    fill = alt.Gradient(gradient="linear", stops=[alt.GradientStop(color=COLORS["fill"], offset=0),
                        alt.GradientStop(color=COLORS["fade"], offset=1)], x1=0, x2=0, y1=0, y2=1)
    area = base.mark_area(color=fill, opacity=.75)
    band = alt.Chart(data.dropna(subset=["interval_low", "interval_high"])).mark_area(
        color=COLORS["band"], opacity=.36).encode(x=x, y=alt.Y("interval_low:Q", title="Power (kW)"),
                                            y2="interval_high:Q", detail="band:N")
    line = base.mark_line(color=COLORS["line"], strokeWidth=3)
    tip = [alt.Tooltip("time:N", title="Site time"), alt.Tooltip("predicted_power_w:Q", title="kW", format=".3f"),
           alt.Tooltip("interval_low:Q", title="Low (kW)", format=".3f"),
           alt.Tooltip("interval_high:Q", title="High (kW)", format=".3f"), alt.Tooltip("status:N")]
    hover = base.mark_point(size=220, opacity=.001).encode(tooltip=tip)
    marker = alt.Chart(peak).encode(x=x, y=y)
    dot = marker.mark_circle(color=COLORS["dot"], stroke="white", size=105, opacity=1)
    label = marker.mark_text(dy=-17, fontWeight="bold", fontSize=14, color=COLORS["label"]).encode(text="label:N")
    plot = (area + band + line + dot + label + hover).properties(height=225, background="transparent")
    return plot.configure_view(stroke=None).configure_axis(
        labelColor=COLORS["axis"], titleColor=COLORS["axis"], gridColor=COLORS["grid"], domain=False, ticks=False,
        labelPadding=10, titlePadding=10, labelFontSize=12, titleFontWeight="normal")
