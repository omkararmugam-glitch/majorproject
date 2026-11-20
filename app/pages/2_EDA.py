import streamlit as st

from app.components import pipeline as P
from src.clean import derived_domain_from_report
from src.config import CFG

ds = P.require_dataset(need_clean=True)
if ds is None:
    st.stop()

st.caption(f"Figures are regenerated from **{ds['name']}** by the same `src.eda` functions the pipeline uses — "
           "not loaded from stale PNGs.")

variant = st.segmented_control(
    "Rows used", ["unflagged", "all"], default="unflagged", required=True, key="eda_variant",
    format_func={"unflagged": "Unflagged only (training rows)", "all": "All rows with Pmax"}.get,
    help="Applies to the scatter, diurnal profiles and correlation matrix. The efficiency curve always shows both; "
         "availability, irradiance distribution and the flag plot always use every row.")
if variant == "all":
    st.caption("All-rows view: figures whose titles say 'trainable rows' are drawn here from every row with a "
               "measured Pmax, flagged rows included. Compare with the unflagged view: the difference shows what "
               "the cleaning rules remove.")

figs = P.eda_figures(ds["key"], variant, ds["clean"], ds["report"])
base = figs if variant == "unflagged" else P.eda_figures(ds["key"], "unflagged", ds["clean"], ds["report"])


def show(fid: str, source: dict = figs, caption: str | None = None) -> None:
    val = source.get(fid)
    if isinstance(val, str):
        st.warning(f"This figure cannot be drawn for this dataset ({val}).", icon=":material/image_not_supported:")
        return
    for img in val:
        st.image(img, width="stretch")
    if caption:
        st.caption(caption)


# --------------------------------------------------------------------------- centrepiece
with st.container(border=True):
    st.subheader("Monthly efficiency: Pmax / Gt", anchor=False)
    show("monthly_efficiency", base,
         "Mean Pmax/Gt per month, the module's effective area × efficiency. The dip in the hot months is the "
         "temperature–efficiency effect visible directly in measured data: crystalline-silicon modules lose output "
         "as they heat up, and the bottom panel shows module temperature rising in the same months.")

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.subheader("Pmax vs irradiance", anchor=False)
        show("pmax_vs_gt", caption="Coloured by module temperature: at the same irradiance, hotter modules "
                                   "produce less.")
with c2:
    with st.container(border=True):
        st.subheader("Correlation — permitted features + target", anchor=False)
        leak = sorted(ds["mapping"].leakage) if ds.get("mapping") else []
        show("correlation", caption=(f"Columns detected as leakage ({', '.join(leak)}) are excluded: they are "
                                     "measured with the target (see the cleaning report for the rule that caught "
                                     "each).") if leak else "Only permitted features and the target are shown.")

with st.container(border=True):
    st.subheader("Average diurnal profile by month", anchor=False)
    show("diurnal")

c3, c4 = st.columns(2)
with c3:
    with st.container(border=True):
        st.subheader("Data availability", anchor=False)
        show("availability", base)
with c4:
    with st.container(border=True):
        st.subheader("Irradiance distribution", anchor=False)
        floor = derived_domain_from_report(ds["report"]).get("irradiance", {}).get("min")
        show("gt_distribution", base, (f"The lowest irradiance in this file is {floor:.1f} W/m²: the derived validity "
                                       "floor (what a model trained on it has seen).") if floor is not None else None)
    with st.container(border=True):
        st.subheader("Flagged rows: ratio residuals", anchor=False)
        show("ratio_residuals", base, "Pmax/Gt against module temperature with the reference curve and the "
                                      "±threshold band. Highlighted points are the rows the ratio rule flagged.")

st.header("EDA findings", anchor=False)
findings = base.get("findings")
if isinstance(findings, list):
    st.markdown(findings[0].replace("# EDA findings (facts computed from the data)", ""))
else:
    st.warning(f"Findings could not be computed for this dataset ({findings}).")
