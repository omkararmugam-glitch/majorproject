"""One button, then it runs: ``Start analysis`` replays the site's measured record forward and the dashboard fills in
as it advances. Choosing an hour, a day or a week is a way to LOOK at what is running, never a step that starts it.

What runs, unchanged (src):
  src.expectation.replay      the site's own model over every row of its own record (one vectorised pass, cached per
                              model version: a second run reads the parquet)
  src.expectation.aggregate   day / week totals with their own split-conformal intervals
  src.notable.findings        the windows worth explaining, ranked by the model's own calibration (no LLM)
  findings.summarize          per window: the deterministic claim ledger and the verified written summary (cached)

What this module adds is only the advance: a cursor moves through the record a few days per tick. Every tile is
recomputed over the rows the cursor has passed; a window's finding is released, and its summary computed, when the
cursor passes the window's last day. Nothing waits for the end. No number here is typed: each is computed from the
replay, its aggregates or the findings.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from app import theme
from app.components import fmt, ui

TICK = "0.5s"                 # a fragment rerun while the analysis runs
TICKS_PER_RECORD = 40         # the cursor crosses the record in about this many ticks (days per tick derived from it)
STRIP_DAYS = 30               # day cards in the strip (newest first)
GRANULARITIES = ("hour", "day", "week")
OVERLAYS = ("irradiance", "module temperature", "residual")
FOCUS_SPAN = {"hour": pd.Timedelta(days=1), "day": pd.Timedelta(days=15), "week": pd.Timedelta(weeks=8)}


# --------------------------------------------------------------------------- state
def _skey(sid: str) -> str:
    return f"analysis@{sid}"


def state(sid: str) -> dict:
    return st.session_state.setdefault(_skey(sid), {"status": "idle"})


def _llm() -> bool:
    from app.components import agent as A
    q = A.quota()
    return bool(q.get("key")) and bool(q.get("enough")) and not A.cached_only_on()


def opened_on_results(sid: str) -> None:
    """A site analysed before opens on its results: the findings and summaries already on disk (read, not run)."""
    s = state(sid)
    if s["status"] != "idle":
        return
    from app.components import findings as F
    try:
        f = F.cached(sid)
    except Exception:  # noqa: BLE001  (no cache: the site starts idle)
        f = None
    if f is not None and all(x is not None for x in f["summaries"]):
        s.update(status="done", cursor=None, sums=dict(enumerate(f["summaries"])), elapsed=None, earlier=True)


def start(sid: str) -> None:
    st.session_state[_skey(sid)] = {"status": "running", "cursor": 0, "sums": {}, "t0": time.monotonic(),
                                    "elapsed": 0.0, "errors": []}
    st.session_state.pop(f"focus@{sid}", None)


# --------------------------------------------------------------------------- preparation (src, unchanged)
@st.cache_data(show_spinner=False, max_entries=8)
def prepare(sid: str, version: str) -> dict:
    """The replay, its day / week aggregates and the findings, joined into the frames the dashboard draws from."""
    from src import expectation as E
    from src import notable as N
    from src.registry import site_geometry_or_none, site_metadata
    rep = E.replay(sid).sort_values("local").reset_index(drop=True)
    rep["day"] = rep["local"].dt.normalize()
    rep["inside"] = (rep["actual_w"] >= rep["low_w"]) & (rep["actual_w"] <= rep["high_w"])
    for c in ("expected_w", "actual_w", "low_w", "high_w"):
        rep[c.replace("_w", "_wh")] = rep[c] * rep["step_h"]
    # the clear-sky ceiling: the site's own capacity x clear-sky plane-of-array irradiance (STC efficiency, no losses)
    geo, cap = site_geometry_or_none(sid), site_metadata(sid).get("rated_capacity_w")
    rep["ceiling_wh"], rep["clearsky_poa"] = np.nan, np.nan
    if geo and cap:
        from src.solar import clearsky
        cs = clearsky(rep["local"], geo["lat"], geo["lon"], tilt=geo["tilt"], azimuth=geo["azimuth"],
                      utc_offset_hours=geo.get("utc_offset_hours"), altitude=geo.get("altitude"))
        rep["clearsky_poa"] = cs["clearsky_poa"].to_numpy()
        rep["ceiling_wh"] = cap * rep["clearsky_poa"] / 1000.0 * rep["step_h"]
    agg = {g: E.aggregate(sid, g, rep=E.replay(sid)) for g in ("day", "week")}
    days = _days(rep, agg["day"]["rows"])
    f = N.findings(sid)
    return {"rep": rep, "days": days, "week": agg["week"]["rows"], "a7": {g: a.get("by_version") for g, a in agg.items()},
            "findings": f, "ceiling": bool(geo and cap), "version": version}


def _days(rep: pd.DataFrame, day_rows: pd.DataFrame) -> pd.DataFrame:
    g = rep.groupby("day").agg(expected_wh=("expected_wh", "sum"), actual_wh=("actual_wh", "sum"),
                               ceiling_wh=("ceiling_wh", "sum"), irradiance=("irradiance", "mean"),
                               module_temp=("module_temp", "mean"), rows=("expected_w", "size"),
                               irr_sum=("irradiance", "sum"), cs_sum=("clearsky_poa", "sum"),
                               model_version=("model_version", "first")).reset_index()
    iv = day_rows.rename(columns={"period": "day"})[["day", "model_version", "interval_low_wh", "interval_high_wh"]]
    g = g.merge(iv, on=["day", "model_version"], how="left")
    g["residual_wh"] = g["actual_wh"] - g["expected_wh"]
    g["pct"] = 100 * (g["actual_wh"] / g["expected_wh"] - 1)
    g["below"] = g["actual_wh"] < g["interval_low_wh"]
    # condition: the day's clear-sky index (measured / clear-sky irradiation), labelled by THIS site's own tertiles
    kc = g["irr_sum"] / g["cs_sum"].replace(0, np.nan)
    basis = kc if kc.notna().any() else g["irr_sum"]
    lo, hi = np.nanquantile(basis, [1 / 3, 2 / 3])
    words = ("overcast", "broken", "clear") if kc.notna().any() else ("low light", "medium light", "high light")
    g["condition"] = np.where(basis <= lo, words[0], np.where(basis <= hi, words[1], words[2]))
    g["kc"] = kc
    return g


def _llm_safe_summarize(sid: str, w: dict) -> dict:
    from app.components import findings as F
    return F.summarize(sid, w, live=_llm())


# --------------------------------------------------------------------------- the advance
def _last_day(w: dict) -> pd.Timestamp:
    return pd.Timestamp(w["end"]) - pd.Timedelta(days=1)


def _tick(sid: str, s: dict, p: dict) -> None:
    """One step: move the cursor, then summarise at most one newly released window (each summary is real work)."""
    n = len(p["days"])
    step = max(1, math.ceil(n / TICKS_PER_RECORD))
    if s["cursor"] < n:
        s["cursor"] = min(n, s["cursor"] + step)
    cur = p["days"]["day"].iloc[s["cursor"] - 1]
    for i, w in enumerate(p["findings"]["windows"]):
        if i not in s["sums"] and _last_day(w) <= cur:
            try:
                s["sums"][i] = _llm_safe_summarize(sid, w)
            except Exception as exc:  # noqa: BLE001  (named on the finding, never hidden)
                s["sums"][i] = {"error": f"{type(exc).__name__}: {exc}"}
            break
    s["elapsed"] = time.monotonic() - s["t0"]
    released = [i for i, w in enumerate(p["findings"]["windows"]) if _last_day(w) <= cur]
    if s["cursor"] >= n and all(i in s["sums"] for i in released):
        s["status"] = "done"


def _duration(sec: Optional[float]) -> str:
    if sec is None:
        return ""
    sec = int(round(sec))
    return f"{sec // 60} min {sec % 60:02d} s" if sec >= 60 else f"{sec} s"


# --------------------------------------------------------------------------- the dashboard
def _prefix(p: dict, s: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    n = len(p["days"]) if s.get("cursor") is None else s["cursor"]
    days = p["days"].iloc[:n]
    cur = days["day"].iloc[-1]
    return p["rep"][p["rep"]["day"] <= cur], days, cur


def kpis(rep: pd.DataFrame, days: pd.DataFrame, has_interval: bool, validated: bool) -> None:
    ho = rep[rep["holdout"]]
    err = (rep["actual_w"] - rep["expected_w"]).abs()
    t = []
    t.append(ui.metric_tile("Expectations computed", fmt.count(len(rep)),
                            f"over {fmt.count(len(days))} days · {fmt.count(len(ho))} on hold-out days"))
    if validated and len(ho):
        t.append(ui.metric_tile("Mean absolute error", f"{err[rep['holdout']].mean():.2f} W",
                                f"hold-out days · all rows {err.mean():.2f} W"))
    elif validated:
        t.append(ui.metric_tile("Mean absolute error", fmt.MISSING, "no hold-out day reached yet"))
    else:
        t.append(ui.metric_tile("Mean absolute error", "not measured", "no trained model: no measured error",
                                tone="refused"))
    scored = ho.loc[ho["low_w"].notna()] if "low_w" in ho else ho  # a regime without a valid interval is not a miss
    if has_interval and len(scored):
        cov = scored["inside"].mean()
        none = len(ho) - len(scored)
        t.append(ui.metric_tile("Interval coverage", f"{100 * cov:.1f} %", f"{fmt.count(len(scored))} hold-out rows · "
                                "nominal 90.0 %" + (f" · {fmt.count(none)} with no valid interval" if none else "")))
    elif has_interval:
        t.append(ui.metric_tile("Interval coverage", fmt.MISSING, "no hold-out day reached yet"))
    else:
        t.append(ui.metric_tile("Interval coverage", "no interval", "the physics chain carries none", tone="refused"))
    valid = days["interval_low_wh"].notna()
    if valid.any():
        n_valid = int(valid.sum())
        t.append(ui.metric_tile("Days below the interval", fmt.count(int(days["below"].sum())),
                                f"of {fmt.count(n_valid)} days · {0.05 * n_valid:,.0f} expected by chance below a "
                                "90 % interval"))
    else:
        t.append(ui.metric_tile("Days below the interval", "no interval", "no valid day-level interval",
                                tone="refused"))
    with st.container(border=True, key="kpi_strip"):
        ui.tiles(t)


def _series(p: dict, rep: pd.DataFrame, days: pd.DataFrame, cur: pd.Timestamp, g: str) -> pd.DataFrame:
    """One row per period up to the cursor: expected, measured, interval, ceiling and the three overlays."""
    if g == "day":
        out = days.rename(columns={"day": "t", "interval_low_wh": "low", "interval_high_wh": "high"})
        return out[["t", "expected_wh", "actual_wh", "low", "high", "ceiling_wh", "irradiance", "module_temp",
                    "residual_wh"]]
    if g == "hour":
        r = rep.assign(t=rep["local"].dt.floor("h"))
        out = r.groupby("t").agg(expected_wh=("expected_wh", "sum"), actual_wh=("actual_wh", "sum"),
                                 low=("low_wh", "sum"), high=("high_wh", "sum"), ceiling_wh=("ceiling_wh", "sum"),
                                 irradiance=("irradiance", "mean"), module_temp=("module_temp", "mean")).reset_index()
        if rep["low_w"].isna().all():
            out[["low", "high"]] = np.nan
        out["residual_wh"] = out["actual_wh"] - out["expected_wh"]
        return out
    wk = p["week"]
    wk = wk[wk["period"] + pd.Timedelta(days=6) <= cur]                  # whole weeks the cursor has passed
    extra = rep.assign(t=rep["local"].dt.to_period("W-SUN").dt.start_time).groupby("t").agg(
        ceiling_wh=("ceiling_wh", "sum"), irradiance=("irradiance", "mean"), module_temp=("module_temp", "mean"))
    out = wk.rename(columns={"period": "t", "predicted_wh": "expected_wh", "interval_low_wh": "low",
                             "interval_high_wh": "high"}).merge(extra, left_on="t", right_index=True, how="left")
    out["residual_wh"] = out["actual_wh"] - out["expected_wh"]
    return out[["t", "expected_wh", "actual_wh", "low", "high", "ceiling_wh", "irradiance", "module_temp",
                "residual_wh"]]


FREQ = {"hour": "h", "day": "D", "week": "W-MON"}
CHART_DECIMALS = 1


def _with_gaps(df: pd.DataFrame, g: str) -> pd.DataFrame:
    """Every period of the calendar between the first and the last, empty where nothing was measured: a line
    breaks over a gap instead of drawing a measurement that does not exist."""
    if df.empty:
        return df
    full = pd.date_range(df["t"].min(), df["t"].max(), freq=FREQ[g])
    return df.set_index("t").reindex(full.union(pd.DatetimeIndex(df["t"]))).rename_axis("t").reset_index()


def _axis_config(chart):
    return chart.configure(background="transparent", font=theme.FONT_UI).configure_axis(
        labelFont=theme.FONT_MONO, titleFont=theme.FONT_UI, labelColor=theme.token("text_muted"),
        titleColor=theme.token("text_muted"), gridColor=theme.token("border"), domainColor=theme.token("border"),
        tickColor=theme.token("border"), titleFontWeight=500).configure_legend(
        labelFont=theme.FONT_UI, titleFont=theme.FONT_UI, labelColor=theme.token("text"), orient="top",
        title=None).configure_view(stroke=None)


def chart(df: pd.DataFrame, g: str, overlay: str, focus: Optional[pd.Timestamp], ceiling: bool):
    import altair as alt
    t = theme.token
    unit = "Wh"
    if focus is not None:
        span = FOCUS_SPAN[g]
        df = df[(df["t"] >= focus - span) & (df["t"] <= focus + span)]
    dom = [df["t"].min().isoformat(), df["t"].max().isoformat()]           # one time domain for both panels
    x = alt.X("t:T", title=None, scale=alt.Scale(domain=dom),
              axis=alt.Axis(format="%d %b" if g != "hour" else "%d %b %H:%M", labelOverlap=True))
    yaxis = alt.Axis(minExtent=56)                                         # equal y-axis width: the panels align
    names = {"expected_wh": "expected (model)", "actual_wh": "measured", "ceiling_wh": "clear-sky ceiling"}
    keep = ["expected_wh", "actual_wh"] + (["ceiling_wh"] if ceiling else [])
    long = df.melt(id_vars=["t"], value_vars=keep, var_name="k", value_name="v").assign(series=lambda d: d["k"].map(names))
    domain = [names[k] for k in keep]
    rng = [t("series_model"), t("series_data")] + ([t("text_muted")] if ceiling else [])
    dash = [[1, 0], [1, 0]] + ([[5, 4]] if ceiling else [])
    color = alt.Color("series:N", scale=alt.Scale(domain=domain, range=rng), legend=alt.Legend(symbolStrokeWidth=2))
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["t"], empty=False)
    base = alt.Chart(df).encode(x=x)
    band = base.mark_area(opacity=0.14, color=t("series_model")).encode(
        y=alt.Y("low:Q", title=f"energy ({unit})", axis=yaxis), y2="high:Q") if df["low"].notna().any() else None
    lines = alt.Chart(long).mark_line(strokeWidth=2, interpolate="linear").encode(
        x=x, y=alt.Y("v:Q", title=f"energy ({unit})", axis=yaxis), color=color,
        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=domain, range=dash), legend=None))
    tip = [alt.Tooltip("t:T", title=g, format="%d %b %Y" + (" %H:%M" if g == "hour" else "")),
           alt.Tooltip("expected_wh:Q", title="expected (Wh)", format=",.1f"),
           alt.Tooltip("actual_wh:Q", title="measured (Wh)", format=",.1f"),
           alt.Tooltip("low:Q", title="interval low (Wh)", format=",.1f"),
           alt.Tooltip("high:Q", title="interval high (Wh)", format=",.1f")]
    if ceiling:
        tip.append(alt.Tooltip("ceiling_wh:Q", title="clear-sky ceiling (Wh)", format=",.1f"))
    rule = base.mark_rule(color=t("border"), strokeWidth=1).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)), tooltip=tip).add_params(nearest)
    dots = alt.Chart(long).mark_point(size=60, filled=True, stroke=t("surface"), strokeWidth=2).encode(
        x=x, y="v:Q", color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=rng), legend=None),
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)))
    top = alt.layer(*[c for c in (band, lines, rule, dots) if c is not None]).properties(height=300)
    field, title, fmt_ = {"irradiance": ("irradiance", "W/m²", ",.0f"),
                          "module temperature": ("module_temp", "°C", ",.1f"),
                          "residual": ("residual_wh", "Δ Wh", "+,.1f")}[overlay]
    low_base = alt.Chart(df).encode(x=x, tooltip=[alt.Tooltip("t:T", title=g), alt.Tooltip(f"{field}:Q", title=title,
                                                                                       format=fmt_)])
    if overlay == "residual":
        lower = low_base.mark_bar(color=t("text_muted"), cornerRadius=2).encode(
            y=alt.Y(f"{field}:Q", title=title, axis=yaxis))
        if df["low"].notna().any():
            # the aggregate interval around zero (interval − expected): a residual bar outside the band is outside the
            # period's own split-conformal interval. At week granularity a soiling trend shows as a sawtooth
            iv = df.assign(iv_lo=df["low"] - df["expected_wh"], iv_hi=df["high"] - df["expected_wh"])
            lower = alt.Chart(iv).mark_area(opacity=0.14, color=t("series_model")).encode(
                x=x, y=alt.Y("iv_lo:Q", title=title, axis=yaxis), y2="iv_hi:Q") + lower
        lower = lower + alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=t("border")).encode(y="z:Q")
    else:
        lower = low_base.mark_line(strokeWidth=2, color=t("text_muted")).encode(
            y=alt.Y(f"{field}:Q", title=title, axis=yaxis))
    return _axis_config(top), _axis_config(lower.properties(height=110))


def chart_panel(sid: str, p: dict, rep: pd.DataFrame, days: pd.DataFrame, cur: pd.Timestamp) -> None:
    with st.container(border=True, key="main_chart"):
        c1, c2, c3 = st.columns([3, 2, 3], vertical_alignment="center")
        c1.markdown("**Expected and measured energy**")
        g = c2.segmented_control("Granularity", GRANULARITIES, default="day", required=True, key=f"gran@{sid}",
                                 label_visibility="collapsed")
        ov = c3.segmented_control("Overlay", OVERLAYS, default="irradiance", required=True, key=f"overlay@{sid}",
                                  label_visibility="collapsed")
        focus = st.session_state.get(f"focus@{sid}")
        if focus is not None:
            f1, f2 = st.columns([6, 1], vertical_alignment="center")
            f1.markdown(f'<span class="sysnote">Centred on <span class="num">{pd.Timestamp(focus):%d %b %Y}</span>'
                        "</span>", unsafe_allow_html=True)
            f2.button("Whole record", key=f"unfocus@{sid}", type="tertiary",
                      on_click=lambda: st.session_state.pop(f"focus@{sid}", None))
        df = _with_gaps(_series(p, rep, days, cur, g), g).round(CHART_DECIMALS)   # a drawn line needs no more
        if df.empty:
            st.markdown(f'<span class="sysnote">No complete {g} reached yet.</span>', unsafe_allow_html=True)
            return
        top, lower = chart(df, g, ov, pd.Timestamp(focus) if focus is not None else None, p["ceiling"])
        st.altair_chart(top, width="stretch")                    # one chart: two panels on one time axis
        st.altair_chart(lower, width="stretch")


def _focus(sid: str, day) -> None:
    st.session_state[f"focus@{sid}"] = day


def _signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "−")


def day_strip(sid: str, days: pd.DataFrame) -> None:
    show = days.iloc[::-1].head(STRIP_DAYS)
    with st.container(horizontal=True, key="daystrip", gap="small"):
        for _, d in show.iterrows():
            below = bool(d["below"])
            with st.container(border=True, key=f"daycard{'_below' if below else ''}_{d['day']:%Y%m%d}", width=176):
                st.html(f'<div class="daycard"><div class="d num">{d["day"]:%a %d %b}</div>'
                        f'<div class="c">{ui.e(d["condition"])}</div>'
                        f'<div class="num">{d["actual_wh"]:,.0f} Wh</div>'
                        f'<div class="num r">{_signed(d["pct"])} % vs expected</div>'
                        + ('<div class="flag">below interval</div>' if below else "") + "</div>")
                st.button("Show on chart", key=f"go_{sid}_{d['day']:%Y%m%d}", type="tertiary",
                          on_click=_focus, args=(sid, d["day"]))


def findings_list(sid: str, p: dict, s: dict, cur: pd.Timestamp) -> None:
    from app.components import findings as F
    windows = p["findings"]["windows"]
    released = [(i, w) for i, w in enumerate(windows) if _last_day(w) <= cur]
    st.markdown("#### Findings")
    if not released:
        st.markdown('<span class="sysnote">None yet: a window is judged when the replay has passed it.</span>',
                    unsafe_allow_html=True)
        return
    for i, w in released:
        sm = s["sums"].get(i)
        side = "below" if w["pct_vs_expected"] < 0 else "above"
        tone = "caution" if side == "below" else "notice"
        with st.container(border=True, key=f"card_{tone}_finding_{i}"):
            st.markdown(f'**{F._label(w)}** — <span class="num">{abs(w["pct_vs_expected"]):g} %</span> {side} '
                        "expectation", unsafe_allow_html=True)
            if st.button("Its rows on Forecast", key=f"to_forecast_{sid}_{i}", type="tertiary"):
                from app.components import schedule
                schedule.link_to_rows(sid, w["start"], w["end"])
                st.switch_page("app_pages/forecast.py")
            if sm is None:
                st.markdown(ui.live_line("Summarising and verifying this window"))
                continue
            if sm.get("error"):
                ui.error_state("The summary could not be computed", sm["error"],
                               "the window and its numbers above are unaffected; summarise it again.")
                continue
            _, lines = F._window_lines(w, sm)
            st.markdown("  \n".join(lines))
            with st.expander("evidence · claims"):
                F.window_detail(sid, w, sm)


def live_line(p: dict, s: dict, rep: pd.DataFrame) -> str:
    n = len(p["days"])
    cur = n if s.get("cursor") is None else s["cursor"]
    found = sum(1 for w in p["findings"]["windows"] if _last_day(w) <= p["days"]["day"].iloc[cur - 1])
    return (f"Analysing — {cur:,} of {n:,} days · {len(rep):,} expectations · {found} finding"
            f"{'s' if found != 1 else ''} · {_duration(s.get('elapsed'))} elapsed")


def dashboard(sid: str, has_interval: bool, validated: bool) -> None:
    from src import expectation as E
    running = state(sid)["status"] == "running"

    @st.fragment(run_every=TICK if running else None)
    def body():
        # a fragment re-runs on its own: the page-level guard in main.py is not around it, so it carries its own
        from app.components import failure
        with failure.guard("Sites: analysis dashboard", "The analysis dashboard could not be drawn",
                           intact="Nothing was changed: the site's record, its models and the archive are as they "
                                  "were; the analysis cache is only read here."):
            _body()

    def _body():
        s = state(sid)
        version = str(E.model_version(sid))
        head = st.empty()
        if s["status"] == "running" and "prepared" not in s:
            head.markdown(ui.live_line("Analysing — computing the model's expectation for every measured step"))
        p = prepare(sid, version)
        s["prepared"] = True
        if s["status"] == "running":
            _tick(sid, s, p)
        rep, days, cur = _prefix(p, s)
        if s["status"] == "running":
            head.markdown(ui.live_line(live_line(p, s, rep)))
        else:
            with head.container():
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                took = ("analysed earlier; results read from this site's own cache" if s.get("earlier")
                        else f"took {_duration(s.get('elapsed'))}")
                c1.markdown(f'<span class="sysnote">Analysed — <span class="num">{len(p["days"]):,}</span> days · '
                            f'<span class="num">{len(rep):,}</span> expectations · '
                            f'<span class="num">{len(p["findings"]["windows"])}</span> findings · {took}</span>',
                            unsafe_allow_html=True)
                if c2.button("Re-analyse", key=f"reanalyse@{sid}", type="tertiary"):
                    start(sid)
                    st.rerun()
        kpis(rep, days, has_interval, validated)
        chart_panel(sid, p, rep, days, cur)
        day_strip(sid, days)
        findings_list(sid, p, s, cur)
        if s["status"] == "done" and running:
            st.rerun()                                  # stop ticking: the whole page redraws once, finished

    body()


def render(sid: str, has_interval: bool, validated: bool) -> bool:
    """The Start control (before a first run) or the dashboard. Returns True once an analysis has started or exists."""
    opened_on_results(sid)
    s = state(sid)
    if s["status"] == "idle":
        with st.container(key="start_row", horizontal=True, horizontal_alignment="center"):
            if st.button("Start analysis", key=f"start@{sid}", type="primary"):
                start(sid)
                st.rerun()
        return False
    dashboard(sid, has_interval, validated)
    return True


def archive_table(sid: str) -> None:
    """The day archive the dashboard was drawn from (inside 'how this was derived')."""
    from src import expectation as E
    p = prepare(sid, str(E.model_version(sid)))
    d = p["days"]
    ui.data_table(pd.DataFrame({
        "day": d["day"].dt.strftime("%Y-%m-%d"), "condition": d["condition"], "expected (Wh)": d["expected_wh"],
        "measured (Wh)": d["actual_wh"], "difference (%)": d["pct"],
        "90 % interval (Wh)": ["—" if pd.isna(lo) else f"{lo:,.0f} – {hi:,.0f}"
                               for lo, hi in zip(d["interval_low_wh"], d["interval_high_wh"])],
        "below interval": np.where(d["below"], "yes", ""), "rows": d["rows"], "model version": d["model_version"]}),
        formats={"expected (Wh)": lambda v: f"{v:,.0f}", "measured (Wh)": lambda v: f"{v:,.0f}",
                 "difference (%)": lambda v: f"{v:+.1f}"}, max_height=420)
