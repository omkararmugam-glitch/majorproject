"""Show the working: every derived number gets the figure that shows how it was derived.

Each figure answers "where did this number come from" or "what did you remove from my data", and is drawn beside the
number it explains. The inputs are the objects src already produced (the ingestion state, the replay, the site's
geometry): nothing is re-derived here, and a number the system did not derive (a capacity stated in the file) gets no
figure. Colours are the semantic tokens: measured data in the DATA colour, model output in the MODEL colour, excluded
points in the refused slate (never red); monospace tabular figures on every axis; no explanatory sentence beneath any
chart (titles and axis labels carry it).

  Data      1 cleaning before / after   2 capacity fit   3 temperature-coefficient fit   4 validity domain
            5 defect timeline
  Models    6 predicted against actual  7 residuals and coverage by hour of day   (8, the ESS map: app.components.ess_panel)
  Sites     9 daylight window by day of year          (10, weekly residuals with the aggregate interval: the residual
                                                         overlay of app.components.analysis.chart at week granularity)
"""
from __future__ import annotations

from typing import Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import theme
from src.config import CFG

MAX_POINTS = 6000             # a scatter is thinned (every k-th row, deterministic) above this; the counts stay exact


def _style(chart, title: str):
    from app.components.analysis import _axis_config
    return _axis_config(chart.properties(title=alt.TitleParams(title, anchor="start", font=theme.FONT_UI, fontSize=13,
                                                               fontWeight=600, color=theme.token("text"))))


def _thin(df: pd.DataFrame) -> pd.DataFrame:
    k = int(np.ceil(len(df) / MAX_POINTS)) if len(df) > MAX_POINTS else 1
    return df.iloc[::k]


def _show(chart) -> None:
    st.altair_chart(chart, width="stretch")


# =========================================================================== Data (the upload's ingestion state)
def _reason(flag: str) -> str:
    first = str(flag or "").split("|")[0]
    return first.split(":")[0] or "kept"


def cleaning(state: dict) -> None:
    """1. Power against irradiance, every raw point: kept in the DATA colour, excluded in slate, shaped by reason."""
    t = theme.token
    from src.schema import IRRADIANCE, POWER
    c = state.get("clean")
    if c is None or IRRADIANCE not in c or POWER not in c:
        return
    df = pd.DataFrame({"irradiance": c[IRRADIANCE].to_numpy(float), "power": c[POWER].to_numpy(float),
                       "reason": [("kept" if k else _reason(f)) for k, f in zip(c["is_trainable"], c["quality_flag"])]})
    q = state["intake"].quarantine_frame() if state.get("intake") is not None and hasattr(state["intake"],
                                                                                          "quarantine_frame") else None
    m = state.get("mapping")
    if q is not None and len(q) and m is not None:
        g, p = m.columns.get(IRRADIANCE), m.columns.get(POWER)
        if g in q and p in q:
            df = pd.concat([df, pd.DataFrame({"irradiance": pd.to_numeric(q[g], errors="coerce"),
                                              "power": pd.to_numeric(q[p], errors="coerce"),
                                              "reason": "quarantined: " + q["quarantine_reason"].astype(str).str.split(
                                                  r" \(| at ", regex=True).str[0].str[:40]})])
    counts = df["reason"].value_counts()
    top = [r for r in counts.index if r != "kept"][:5]
    df["reason"] = np.where(df["reason"].isin(top + ["kept"]), df["reason"], "other excluded")
    counts = df["reason"].value_counts()
    df["label"] = df["reason"].map(lambda r: f"{r} ({counts[r]:,})")
    order = [f"kept ({counts.get('kept', 0):,})"] + [f"{r} ({counts[r]:,})" for r in counts.index if r != "kept"]
    df = df.dropna(subset=["irradiance", "power"])
    kept, out = df[df["reason"] == "kept"], df[df["reason"] != "kept"]
    x = alt.X("irradiance:Q", title="irradiance (W/m²)")
    y = alt.Y("power:Q", title="power (W)")
    a = alt.Chart(_thin(kept)).mark_circle(size=9, opacity=0.35, color=t("series_data")).encode(
        x=x, y=y, shape=alt.Shape("label:N", scale=alt.Scale(domain=order), legend=alt.Legend(title=None)))
    b = alt.Chart(_thin(out)).mark_point(size=28, filled=False, strokeWidth=1.2, color=t("state_refused")).encode(
        x=x, y=y, shape=alt.Shape("label:N", scale=alt.Scale(domain=order)))
    _show(_style((a + b).properties(height=300), f"Cleaning: {counts.get('kept', 0):,} kept · "
                                                 f"{int(counts.sum() - counts.get('kept', 0)):,} excluded"))


def capacity(state: dict) -> None:
    """2. The capacity fit: the rows used, the fitted line at 25 °C, and the STC point with its value."""
    t = theme.token
    from src.ingestion import ladders as L
    from src.schema import IRRADIANCE, POWER
    rung = (state.get("ladders") or {}).get("capacity")
    if rung is None or rung.value is None or rung.rung == "stated in the file":
        return                                                      # not derived: no figure
    sun = L._sunlit(state["canonical"], state.get("daylight"))
    if not len(sun):
        return
    if rung.rung == "STC extrapolation":
        used = sun.loc[sun[IRRADIANCE] >= sun[IRRADIANCE].quantile(CFG.STC_FIT_TOP_QUANTILE)]
        how = f"robust fit on the top {100 * (1 - CFG.STC_FIT_TOP_QUANTILE):.0f} % of irradiance, line at 25 °C"
    else:
        used = sun
        how = f"{CFG.CAPACITY_HIGH_QUANTILE:.0%} quantile of P / G × 1000"
    pts = pd.DataFrame({"irradiance": sun[IRRADIANCE].to_numpy(float), "power": sun[POWER].to_numpy(float),
                        "used": sun.index.isin(used.index)})
    x = alt.X("irradiance:Q", title="irradiance (W/m²)", scale=alt.Scale(domain=[0, max(1050, pts.irradiance.max())]))
    y = alt.Y("power:Q", title="power (W)")
    other = alt.Chart(_thin(pts[~pts.used])).mark_circle(size=8, opacity=0.25, color=t("state_refused")).encode(x=x, y=y)
    fit = alt.Chart(_thin(pts[pts.used])).mark_circle(size=10, opacity=0.45, color=t("series_data")).encode(x=x, y=y)
    line = alt.Chart(pd.DataFrame({"irradiance": [0, 1000], "power": [0, rung.value]})).mark_line(
        color=t("series_model"), strokeWidth=2).encode(x=x, y=y)
    stc = pd.DataFrame({"irradiance": [1000.0], "power": [float(rung.value)],
                        "label": [f"{rung.value:,.0f} W at STC" + (f" (95 % CI {rung.ci[0]:,.0f}–{rung.ci[1]:,.0f})"
                                                                     if rung.ci else "")]})
    dot = alt.Chart(stc).mark_point(size=120, filled=True, color=t("series_model")).encode(x=x, y=y)
    lab = alt.Chart(stc).mark_text(align="right", dx=-10, dy=-12, font=theme.FONT_MONO, color=t("text")).encode(
        x=x, y=y, text="label:N")
    _show(_style((other + fit + line + dot + lab).properties(height=280),
                 f"Capacity = {rung.value:,.0f} W · {how} · {len(used):,} rows"))


def temperature_coefficient(state: dict) -> None:
    """3. Irradiance-normalised power against module temperature: the fitted slope and gamma with its CI."""
    t = theme.token
    from src.ingestion import ladders as L
    from src.schema import IRRADIANCE, MODULE_TEMP, POWER
    lad = state.get("ladders") or {}
    g, cap = lad.get("temperature coefficient"), lad.get("capacity")
    if g is None or g.value is None or cap is None or cap.value is None:
        return
    sun = L._sunlit(state["canonical"], state.get("daylight"))
    tcol = MODULE_TEMP if MODULE_TEMP in sun and sun[MODULE_TEMP].notna().sum() >= CFG.STC_FIT_MIN_ROWS else None
    if tcol is None:
        est = L.cell_temperature_estimate(sun)
        if est is None:
            return
        sun, tcol = sun.assign(_t=est), "_t"
    top = sun.loc[sun[IRRADIANCE] >= sun[IRRADIANCE].quantile(CFG.STC_FIT_TOP_QUANTILE)].dropna(subset=[tcol])
    if not len(top):
        return
    a = cap.value / 1000.0
    df = pd.DataFrame({"temp": top[tcol].to_numpy(float),
                       "norm": (top[POWER] / (top[IRRADIANCE] / 1000.0)).to_numpy(float)})
    tt = np.linspace(df["temp"].min(), df["temp"].max(), 2)
    line = pd.DataFrame({"temp": tt, "norm": 1000 * a * (1 + g.value * (tt - 25))})
    x = alt.X("temp:Q", title=("module" if tcol == MODULE_TEMP else "estimated cell") + " temperature (°C)")
    y = alt.Y("norm:Q", title="power per 1000 W/m² (W)", scale=alt.Scale(zero=False))
    pts = alt.Chart(_thin(df)).mark_circle(size=10, opacity=0.4, color=t("series_data")).encode(x=x, y=y)
    ln = alt.Chart(line).mark_line(color=t("series_model"), strokeWidth=2).encode(x=x, y=y)
    ci = f" (95 % CI {100 * g.ci[0]:+.3f} to {100 * g.ci[1]:+.3f})" if g.ci else ""
    _show(_style((pts + ln).properties(height=260),
                 f"Temperature coefficient = {100 * g.value:+.3f} %/°C{ci} · {len(df):,} rows"))


def validity_domain(state_or_frame, domain: Optional[dict]) -> None:
    """4. Observation density over irradiance x module temperature, with the derived domain boundary drawn."""
    t = theme.token
    from src.schema import IRRADIANCE, MODULE_TEMP
    c = state_or_frame.get("clean") if isinstance(state_or_frame, dict) else state_or_frame
    if c is None or IRRADIANCE not in c or MODULE_TEMP not in c or not domain or "irradiance" not in domain or "module_temp" not in domain:
        return
    tr = c.loc[c["is_trainable"]] if "is_trainable" in c else c
    df = pd.DataFrame({"irradiance": tr[IRRADIANCE].to_numpy(float), "temp": tr[MODULE_TEMP].to_numpy(float)}).dropna()
    if df.empty:
        return
    gi, ti = domain["irradiance"], domain["module_temp"]
    heat = alt.Chart(df).mark_rect().encode(
        x=alt.X("irradiance:Q", bin=alt.Bin(maxbins=30), title="irradiance (W/m²)"),
        y=alt.Y("temp:Q", bin=alt.Bin(maxbins=20), title="module temperature (°C)"),
        color=alt.Color("count():Q", title="rows", scale=alt.Scale(range=[t("surface"), t("series_data")])))
    box = alt.Chart(pd.DataFrame({"x": [gi["min"]], "x2": [gi["max"]], "y": [ti["min"]], "y2": [ti["max"]]})).mark_rect(
        fill=None, stroke=t("series_model"), strokeWidth=2).encode(x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q")
    _show(_style((heat + box).properties(height=260),
                 f"Validity domain: irradiance {gi['min']:,.0f}–{gi['max']:,.0f} W/m² · module "
                 f"{ti['min']:.1f}–{ti['max']:.1f} °C · outside it, no number"))


def defect_timeline(state: dict) -> None:
    """5. One band per defect class over the record's span: nulls, repairs applied, quarantined, imputed."""
    t = theme.token
    from src.schema import IRRADIANCE, POWER
    c = state.get("clean")
    if c is None:
        return
    rows = []
    untimed = 0
    time = pd.to_datetime(c[CFG.TIME_COL])
    nulls = c[POWER].isna()
    if IRRADIANCE in c:
        nulls |= c[IRRADIANCE].isna()
    if state.get("power_only") and "quality_flag" in c:
        flags = c["quality_flag"].fillna("")
        for rule, label in (("bound_violation:power", "negative power"), ("stuck_sensor", "frozen power")):
            hits = flags.str.contains(rule, regex=False)
            for d, n in time[hits].dt.normalize().value_counts().items():
                rows.append({"day": d, "class": label, "n": int(n)})
    rows += [{"day": d, "class": "nulls", "n": int(n)} for d, n in nulls.groupby(time.dt.normalize()).sum().items() if n]
    res = state.get("result") or {}
    for r in res.get("repairs", []):
        if r.get("outcome") == "repaired":
            for d in r.get("days") or []:
                rows.append({"day": pd.Timestamp(d), "class": "repairs applied", "n": int(r.get("rows") or 0)})
    q = state["intake"].quarantine_frame() if state.get("intake") is not None and hasattr(state["intake"],
                                                                                          "quarantine_frame") else None
    m = state.get("mapping")
    if q is not None and len(q) and m is not None and m.columns.get(CFG.TIME_COL) in q:
        qt = pd.to_datetime(q[m.columns[CFG.TIME_COL]], format="mixed", errors="coerce").dropna()
        untimed = len(q) - len(qt)
        rows += [{"day": d, "class": "quarantined", "n": int(n)} for d, n in qt.dt.normalize().value_counts().items()]
    imp = getattr(state.get("intake"), "imputed_times", None) or []
    if imp:
        it = pd.to_datetime(pd.Series(imp), errors="coerce").dropna()
        rows += [{"day": d, "class": "imputed", "n": int(n)} for d, n in it.dt.normalize().value_counts().items()]
    span = [time.min().normalize(), time.max().normalize()]
    df = pd.DataFrame(rows, columns=["day", "class", "n"])
    if df.empty:                                       # an empty strip would look the same for every clean dataset
        st.html('<p class="sysnote">Defects in time: no null, repair, quarantine or imputation on any day.</p>')
        return
    classes = ["nulls", "negative power", "frozen power", "repairs applied", "quarantined", "imputed"]
    present = set(df["class"])
    classes = [label for label in classes if label in present]
    base = alt.Chart(df).encode(
        x=alt.X("day:T", title=None, scale=alt.Scale(domain=[s.isoformat() for s in span]),
                axis=alt.Axis(format="%d %b %Y", labelOverlap=True)),
        y=alt.Y("class:N", sort=classes, scale=alt.Scale(domain=classes), title=None),
        tooltip=[alt.Tooltip("day:T", format="%d %b %Y"), "class:N", alt.Tooltip("n:Q", title="rows")])
    marks = base.mark_tick(thickness=3, size=18, color=t("state_refused"))
    tot = df.groupby("class")["n"].sum()
    title = "Defects in time \u00b7 " + " \u00b7 ".join(
        f"{k} {int(tot.get(k, 0)):,} rows on {int((df['class'] == k).sum())} days" for k in classes)
    if untimed:
        title = [title, f"{untimed} quarantined rows with unreadable timestamps omitted"]
    _show(_style(marks.properties(height=150), title))


# =========================================================================== Models (the site's replay)
def _holdout(sid: str) -> pd.DataFrame:
    from app.components.analysis import prepare
    from src import expectation as E
    rep = prepare(sid, str(E.model_version(sid)))["rep"]
    return rep[rep["holdout"] & rep["low_w"].notna() & rep["expected_w"].notna()]


def predicted_vs_actual(sid: str) -> None:
    """6. Predicted against actual on hold-out rows, the conformal band around the identity line, outside marked."""
    t = theme.token
    ho = _holdout(sid)
    if ho.empty:
        return
    half = (ho["high_w"] - ho["expected_w"]).to_numpy()
    bins = pd.cut(ho["expected_w"], 24)
    band = pd.DataFrame({"x": ho.groupby(bins, observed=True)["expected_w"].mean(),
                         "h": pd.Series(half, index=ho.index).groupby(bins, observed=True).median()}).dropna()
    band = band.assign(lo=band.x - band.h, hi=band.x + band.h)
    pts = pd.DataFrame({"x": ho["expected_w"], "y": ho["actual_w"],
                        "where": np.where(ho["inside"], "inside", "outside the interval")})
    out_n = int((pts["where"] != "inside").sum())
    X = alt.X("x:Q", title="predicted (W)")
    Y = alt.Y("y:Q", title="actual (W)")
    area = alt.Chart(band).mark_area(opacity=0.14, color=t("series_model")).encode(x="x:Q", y="lo:Q", y2="hi:Q")
    ident = alt.Chart(pd.DataFrame({"x": [0, pts.x.max()], "y": [0, pts.x.max()]})).mark_line(
        color=t("series_model"), strokeWidth=1.5).encode(x=X, y=Y)
    a = alt.Chart(_thin(pts[pts["where"] == "inside"])).mark_circle(size=9, opacity=0.35, color=t("series_data")).encode(
        x=X, y=Y)
    b = alt.Chart(pts[pts["where"] != "inside"]).mark_circle(size=16, opacity=0.8, color=t("state_caution")).encode(
        x=X, y=Y)
    _show(_style((area + ident + a + b).properties(height=300),
                 f"Predicted against actual · hold-out · {len(pts):,} rows · {out_n:,} outside the "
                 f"{100 * (1 - CFG.CONFORMAL_ALPHA):.0f} % interval ({100 * out_n / len(pts):.1f} %)"))


def residuals_by_hour(sid: str) -> None:
    """7. Residuals by hour of day, and the interval's realised coverage per hour against the nominal line."""
    t = theme.token
    ho = _holdout(sid)
    if ho.empty:
        return
    df = pd.DataFrame({"hour": ho["local"].dt.hour, "residual": ho["actual_w"] - ho["expected_w"],
                       "inside": ho["inside"].astype(float)})
    box = alt.Chart(df).mark_boxplot(extent="min-max", size=14, color=t("series_data"), opacity=0.7).encode(
        x=alt.X("hour:O", title=None), y=alt.Y("residual:Q", title="actual − predicted (W)"))
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=t("border")).encode(y="z:Q")
    cov = df.groupby("hour").agg(coverage=("inside", "mean"), n=("inside", "size")).reset_index()
    nominal = 1 - CFG.CONFORMAL_ALPHA
    c = alt.Chart(cov).mark_line(point=True, color=t("series_model"), strokeWidth=2).encode(
        x=alt.X("hour:O", title="hour of day (site local)"),
        y=alt.Y("coverage:Q", title="coverage", scale=alt.Scale(domain=[max(0.0, cov.coverage.min() - 0.05), 1]),
                axis=alt.Axis(format=".0%")), tooltip=["hour:O", alt.Tooltip("coverage:Q", format=".1%"), "n:Q"])
    nom = alt.Chart(pd.DataFrame({"y": [nominal]})).mark_rule(color=t("text_muted"), strokeDash=[5, 4]).encode(y="y:Q")
    top = (box + zero).properties(height=200)
    low = (c + nom).properties(height=130)
    _show(_style(alt.vconcat(top, low).resolve_scale(x="shared"),
                 f"Residuals and coverage by hour · hold-out · nominal {100 * nominal:.0f} % dashed"))


# =========================================================================== Sites (geometry and record)
def daylight_window(sid: str) -> None:
    """9. Sunrise and sunset by day of year from the site's own geometry, with the record's actual first / last sample."""
    t = theme.token
    from src.registry import site_geometry_or_none
    from src.site_data import load_site_clean
    from src.solar import solar_position
    geo = site_geometry_or_none(sid)
    if geo is None:
        return
    rec = load_site_clean(sid)
    tm = pd.to_datetime(rec[CFG.TIME_COL])
    day = tm.dt.normalize()
    data = pd.DataFrame({"day": day, "h": tm.dt.hour + tm.dt.minute / 60}).groupby("day")["h"].agg(["min", "max"])
    days = pd.date_range(day.min(), day.max(), freq="D")
    grid = pd.DatetimeIndex([d + pd.Timedelta(minutes=m) for d in days for m in range(0, 1440, 10)])
    sp = solar_position(grid, geo["lat"], geo["lon"], geo["utc_offset_hours"], geo["altitude"])
    up = pd.Series(sp["elevation"].to_numpy() > 0, index=grid)
    hrs = pd.Series(grid.hour + grid.minute / 60, index=grid)
    sun = pd.DataFrame({"sunrise": hrs[up].groupby(up[up].index.normalize()).min(),
                        "sunset": hrs[up].groupby(up[up].index.normalize()).max()})
    sun.index.name = "day"
    s = sun.reset_index()
    d = data.reset_index().rename(columns={"min": "first", "max": "last"})
    x = alt.X("day:T", title=None, axis=alt.Axis(format="%b", labelOverlap=True))
    band = alt.Chart(s).mark_area(opacity=0.12, color=t("series_model")).encode(
        x=x, y=alt.Y("sunrise:Q", title="hour of day (site local)", scale=alt.Scale(domain=[0, 24])), y2="sunset:Q")
    edges = alt.Chart(s.melt("day", value_name="h")).mark_line(color=t("series_model"), strokeWidth=1.5).encode(
        x=x, y="h:Q", detail="variable:N")
    pts = alt.Chart(d.melt("day", value_name="h")).mark_circle(size=10, color=t("series_data"), opacity=0.7).encode(
        x=x, y="h:Q")
    length = (s["sunset"] - s["sunrise"])
    _show(_style((band + edges + pts).properties(height=240),
                 f"Daylight window · sun above the horizon {length.min():.1f}–{length.max():.1f} h · "
                 "points: the record's first and last sample each day"))
