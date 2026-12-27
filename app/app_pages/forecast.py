"""FORECAST: what is predicted, interval by interval, and was it right. Three tabs, never confused.

Forecast (default): tomorrow's rows, which exist nowhere in the upload (src.tomorrow, app.components.forecast_view):
weather fetched for a future date, no actual, no residual and no expected error. Replay (a separate tab): the site's
own model over its own measured record, so every row has an actual, a residual and a status (inside · outside · no
prediction · no interval); it answers "was the model right", never "what will it produce". Month: the next
month as a ladder (forecast weather while the source serves it, climatology after), drawn so the two regimes and
their crossover are visible (app.components.month_view); its one chart is the only chart on this page.

Never on this page otherwise: a chart, a findings list, a summary (those are Sites). A row opens its window on Sites; a Sites
finding opens its rows here. Both read the same selected site; with none selected this page points to Sites.
"""
import pandas as pd
import streamlit as st

from app.components import pipeline as P
from app.components import schedule as S
from app.components import sitekey as K
from app.components import states, ui
from src.config import CFG


def _window(sid: str, rep: pd.DataFrame, reached: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    days = rep["local"].dt.normalize()
    first, last = days.min(), min(days.max(), reached)
    linked = st.session_state.get(S._wkey(sid))
    c1, c2 = st.columns([2, 2], vertical_alignment="bottom")
    span = c1.segmented_control("Span", ["day", "week"], default="day", required=True, key=f"fc_span@{sid}")
    default = linked[0] if linked else last
    default = min(max(pd.Timestamp(default), first), last)
    day = pd.Timestamp(c2.date_input("From", default.date(), min_value=first.date(), max_value=last.date(),
                                     key=f"fc_day@{sid}"))
    end = day + (pd.Timedelta(days=7) if span == "week" else pd.Timedelta(days=1))
    if linked and day == pd.Timestamp(linked[0]):
        end = max(end, pd.Timestamp(linked[1]))
    return day, end


def _reached(sid: str, rep: pd.DataFrame) -> pd.Timestamp:
    """The day the Sites replay has reached while it runs; otherwise the whole record."""
    from app.components import analysis
    s = analysis.state(sid)
    if s.get("status") == "running" and s.get("cursor"):
        from src import expectation as E
        p = analysis.prepare(sid, str(E.model_version(sid)))
        return p["days"]["day"].iloc[max(s["cursor"] - 1, 0)]
    return rep["local"].max().normalize()


def replay(sid: str) -> None:
    from src import expectation as E
    rep = S._replay(sid, str(E.model_version(sid)))
    if rep.empty:
        ui.empty_state("Nothing to replay", f"{sid} has no trainable measured rows to replay.",
                       "open the site on Sites for what its record does contain.")
        return
    reached = _reached(sid, rep)
    start, end = _window(sid, rep, reached)
    filt = st.segmented_control("Rows", S.FILTERS, default="Daylight", required=True, key=f"fc_filter@{sid}")
    with st.expander("What-if (hypothetical: never written to the archive)"):
        w1, w2 = st.columns(2)
        cloud = w1.slider("Cloud: irradiance reduced by", 0, 90, 0, step=5, format="%d %%", key=f"fc_cloud@{sid}")
        dtemp = w2.slider("Temperature shift (ambient and cell)", -15, 15, 0, step=1, format="%+d °C",
                          key=f"fc_dtemp@{sid}")
    st.session_state[f"fc_report@{sid}"] = {"mode": "Replay", "start": str(start), "end": str(end),   # for the report
                                            "filter": filt, "cloud": cloud, "dtemp": dtemp}
    df = S.build(sid, start, end, cloud / 100.0, float(dtemp))
    df = S.apply_filter(df, filt, S.peak_hours(sid, str(E.model_version(sid)))).reset_index(drop=True)
    hyp = df.attrs.get("hypothetical")
    head = (f"HYPOTHETICAL · irradiance −{cloud} %, temperature {dtemp:+d} °C · not a forecast, never archived" if hyp
            else "REPLAY · the site's model on the conditions measured at each step, beside what was measured")
    st.html(f'<div class="card card-{"caution" if hyp else "notice"}"><h4>{ui.icon("info")}{ui.e(head)}</h4>'
            f'<p class="meta">Times: {ui.e(S._tz(sid))} · α = {CFG.CONFORMAL_ALPHA:g}, every status judged at that α'
            + (" · peak window: hours " + ", ".join(f"{h:02d}" for h in S.peak_hours(sid, str(E.model_version(sid))))
               if filt == "Peak window" else "") + "</p></div>")
    if df.empty:
        ui.empty_state("No rows in this window", "The replay holds no row for these dates under this filter.",
                       "choose another day, or show all intervals.")
        return
    _rows(sid, df, start, end, hyp)


def _rows(sid: str, df: pd.DataFrame, start, end, hyp: bool) -> None:
    """Render the selected window once inside a bounded, scrollable table."""
    sig = (str(start), str(end), len(df), hyp, st.session_state.get(f"fc_filter@{sid}"))
    if st.session_state.get(f"fc_sig@{sid}") != sig:
        st.session_state[f"fc_sig@{sid}"] = sig
        st.session_state.pop(f"fc_sel@{sid}", None)

    @st.fragment
    def body():
        from app.components import failure
        with failure.guard("Forecast: schedule table", "The schedule could not be drawn",
                           intact="Nothing was changed: the replay, the archive and the site's models are only read."):
            part = df
            sel = st.session_state.get(f"fc_sel@{sid}")
            clicked = S.table(S.replay_columns(CFG.CONFORMAL_ALPHA, hyp), S.replay_rows(part), f"fc_table@{sid}", sel)
            if clicked is not None:
                st.session_state[f"fc_sel@{sid}"] = sel = int(clicked)
            st.caption(S.footer(part))
            if sel is not None and sel < len(part):
                r = part.iloc[sel]
                S.provenance(sid, r)
                if st.button("Open this window on Sites", key=f"fc_to_sites@{sid}", type="tertiary"):
                    st.session_state[f"focus@{sid}"] = r["local"].normalize()
                    st.session_state[f"site_section_{sid}"] = "Analysis"
                    st.switch_page("app_pages/sites.py")

    body()


def render() -> None:
    if not K.has_selection():
        ui.empty_state("No site chosen", "A forecast belongs to one site, and there is no default site.",
                       "choose a site in the sidebar, or open Sites.")
        st.page_link(states.SITES_PAGE, label="Go to Sites")
        return
    sid = P.selected_site()
    from src.registry import has_model, site_dir
    if not (has_model("conditional_env", sid) or (site_dir(sid) / "pvwatts_physics.json").exists()):
        ui.empty_state(f"{sid} has no model to replay", "Neither a trained performance model nor a physics chain is on "
                       "disk for this site, so there is no prediction to schedule.",
                       "upload the site's dataset on Data: the chain trains it.")
        return
    # Forecast (default): rows the upload does not contain. Replay: the upload's own rows, scored. Month: the ladder.
    # Forecast and Month fetch weather, so they run only when their tab is open; Replay reads the record only.
    fc, rp, mo = st.tabs(["Forecast", "Replay", "Month"], key=f"fc_mode@{sid}", on_change="rerun")
    with fc:
        if fc.open:
            from app.components import forecast_view
            forecast_view.render(sid)
    with rp:
        if rp.open:
            replay(sid)
    with mo:
        if mo.open:
            from app.components import month_view
            month_view.render(sid)


from app.components import report_download  # noqa: E402

_reports = report_download.top_right("Forecast")          # filled once the page ran: the report reads what it showed
render()
report_download.page_buttons("forecast", _reports)
