"""Models page: where this site's model needs data (src/ess_map.py, read-only over its calibration set)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components import ui
from app.theme import token


def _mix(a: str, b: str, t: float) -> str:
    """One hue, light to dark: the low end is a tint of the accent, never the page surface itself (it would vanish)."""
    pa, pb = (tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) for h in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def render(site_id: str) -> None:
    from src import ess_map
    m = ess_map.load(site_id)
    if m is None:
        ui.empty_state("Not computed", f"No ESS map for {site_id} yet.", "run scripts/corpus_probe/run_ess_maps.py.")
        return
    if not m["available"]:
        ui.empty_state("Unavailable for this site", m["reason"] + ".", "nothing to do: A7 does not apply here.")
        return
    cells = pd.DataFrame([c for c in m["cells"] if c["state"] != "unreachable"])     # unreachable: not a gap, not drawn
    cells["irradiance"] = cells.apply(lambda c: f"{c.g_lo:.0f}–{c.g_hi:.0f}", axis=1)
    cells["module_temp"] = cells.apply(lambda c: f"{max(c.t_lo, 0):.0f}–{c.t_hi:.0f}", axis=1)
    cells["ess"] = cells["ess_median"]
    cells["contour"] = cells["share_below"].fillna(0) > 0
    order_g = list(dict.fromkeys(cells.sort_values("g_lo")["irradiance"]))
    order_t = list(dict.fromkeys(cells.sort_values("t_lo", ascending=False)["module_temp"]))
    base = alt.Chart(cells).encode(
        x=alt.X("irradiance:O", sort=order_g, title="Irradiance (W/m²)"),
        y=alt.Y("module_temp:O", sort=order_t, title="Module temperature (°C)"),
        tooltip=[alt.Tooltip("irradiance:N", title="W/m²"), alt.Tooltip("module_temp:N", title="°C"),
                 alt.Tooltip("n:Q", title="calibration points"), alt.Tooltip("ess:Q", title="median ESS", format=".1f"),
                 alt.Tooltip("ess_min:Q", title="lowest ESS", format=".1f"), alt.Tooltip("state:N", title="state")])
    filled = base.transform_filter("datum.n > 0").mark_rect(stroke=token("surface"), strokeWidth=2).encode(
        color=alt.Color("ess:Q", title="median ESS",
                        scale=alt.Scale(type="log", range=[_mix(token("surface"), token("accent"), 0.25), token("accent")])))
    contour = base.transform_filter("datum.contour").mark_rect(fill=None, stroke=token("text"), strokeWidth=2)
    empty = base.transform_filter("datum.n == 0").mark_rect(fill=None, stroke=token("text_muted"), strokeDash=[4, 3])
    from app.components.working import _style
    title = (f"Effective calibration sample · (1−α)/α = {m['ess_required']:.0f} for a {1 - m['alpha']:.0%} interval · "
             "outlined: some states below it (A7) · dashed: reachable, never measured")
    st.altair_chart(_style((filled + contour + empty).properties(height=260), title), width="stretch")
    if m["data_needs"]:
        st.markdown("**Measurements most likely to extend this model's valid range:**")
        for i, d in enumerate(m["data_needs"][:8], 1):
            ess = (f"lowest ESS {d['ess_min']:.1f}, needs {d['needs']:.0f}" if d["ess_min"] is not None
                   else f"no measurements, needs {d['needs']:.0f}")
            st.markdown(f"{i}. {d['irradiance']} at {d['module_temp']}: {ess}")
