"""DATA (workspace): upload with the detect-and-correct summary, the three-tier gate, the cleaning report, EDA."""
import dataclasses
import json

import altair as alt
import pandas as pd
import streamlit as st

from app.components import artifacts, fmt, states, ui
from app.components import pipeline as P
from app.components.answer import esc
from app.components.report_tables import render_cleaning_report
from app.theme import token
from src.config import CFG
from src.schema import ColumnMapping
from src.utils.io import _default as json_default


# --------------------------------------------------------------------------- source
def source() -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        with c1:
            up = st.file_uploader("Upload .xlsx or .csv", type=["xlsx", "csv"])
        with c2:
            use_bundled = st.button("Use the bundled 2010 dataset", type="primary")
        if up is not None:
            data = up.getvalue()
            sheet = None
            if up.name.lower().endswith(".xlsx"):
                sheets = P.excel_sheets(data)
                sheet = st.selectbox("Sheet", sheets, index=sheets.index(CFG.SHEET_NAME) if CFG.SHEET_NAME in sheets else 0)
            seen = (up.file_id, sheet)
            if st.session_state.get("last_upload") != seen:
                try:
                    raw = P.read_upload(data, up.name, sheet)
                    P.detect_and_proceed(raw, f"{up.name}" + (f" [{sheet}]" if sheet else ""))
                except Exception as exc:
                    ui.error_state("The file could not be read", f"{type(exc).__name__}: {exc}",
                                   "check that it is a .csv or .xlsx table with a header row, and upload it again.")
                else:
                    st.session_state["last_upload"] = seen
                    st.rerun()
        if use_bundled:
            P.load_bundled_dataset()
            st.rerun()


# --------------------------------------------------------------------------- what was detected
def detection_summary(ds: dict) -> None:
    from src.schema import CANONICAL_UNITS, POWER, TIMESTAMP
    m: ColumnMapping = ds["mapping"]
    with st.container(border=True):
        st.markdown(f"**What the system did with {esc(ds['name'])}**")
        st.markdown("- **Mapped** " + ", ".join(f"`{src}` → {c}" for c, src in m.columns.items()))
        unit = m.units.get(POWER, "W")
        named = {"W": "watts", "kW": "kilowatts", "MW": "megawatts"}.get(unit, unit)
        others = [f"{c} {m.units[c]}" for c in m.columns if c not in (POWER, TIMESTAMP) and m.units.get(c)]
        st.markdown(f"- **Detected {named}** for power" + (f"; {', '.join(others)}" if others else ""))
        for c in m.conversions:
            st.markdown(f"- :orange-badge[converted] `{c['column']}` {c['from_unit']} → "
                        f"{CANONICAL_UNITS.get(c['canonical'], c['to_unit'])} ({esc(c['formula'])}): "
                        f"{esc(c.get('reason', ''))}. Check it: a wrong unit is a 1000× error.")
        if m.excluded_columns:
            st.markdown("- **Excluded as leakage** " + ", ".join(f"`{c}`" for c in m.excluded_columns))
            for c in m.excluded_columns:
                v = m.leakage[c]
                st.caption(f"`{c}`: {esc(v.get('reason', '') if isinstance(v, dict) else v)}")
        else:
            st.markdown("- **No leakage detected**")
        if m.leakage_overrides:
            st.markdown("- **Kept at your request** (flagged as leakage): " + ", ".join(f"`{c}`" for c in m.leakage_overrides))
        if m.missing_optional:
            st.markdown("- **Not in the file**: " + ", ".join(m.missing_optional) + " (never imputed)")
        if ds.get("capacity"):
            st.markdown(f"- **Rated capacity {fmt.power(ds['capacity'])}**, {esc(ds.get('capacity_source', 'entered by you'))}")
    with st.expander("Correct any of this"):
        corrections(ds)


def corrections(ds: dict) -> None:
    """Every detected decision, editable: columns, units, leakage, capacity."""
    from src.schema import CANONICAL, DESCRIPTIONS, REQUIRED, TIMESTAMP, apply_choice_units
    from src.units import CONVERTERS, conversion_record
    raw = ds["raw"]
    proposal = ColumnMapping.from_dict(P.detected_mapping(ds["key"], raw))
    pending = ds["gate"]["tier"] == P.MAPPING_PENDING
    applied: ColumnMapping = proposal if pending else ds["mapping"]
    cols = [str(c) for c in raw.columns]
    NONE, AUTO = "(not in file)", "detect"
    rev = f"{ds['key']}_{ds.get('revision', 0)}"
    rows = []
    for c in CANONICAL:
        amb = applied.ambiguities.get(c)
        chosen_by_user = not pending and applied.units.get(c) != proposal.units.get(c)
        rows.append({"canonical": c, "required": c in REQUIRED, "meaning": DESCRIPTIONS[c],
                     "source column": applied.columns.get(c, NONE),
                     "unit in file": (applied.units.get(c) or AUTO) if chosen_by_user else AUTO,
                     "detected unit": proposal.units.get(c, ""),
                     "why": ("AMBIGUOUS, choose: " + " / ".join(amb)) if amb else
                            (proposal.evidence.get(c, {}).get("reason", "") if c in proposal.columns
                             else "no plausible column found")})
    all_units = list(dict.fromkeys(u for d in CONVERTERS.values() for u in d))
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key=f"map_editor_{rev}", width="stretch",
        disabled=["canonical", "required", "meaning", "detected unit", "why"],
        column_config={"source column": st.column_config.SelectboxColumn(options=[NONE] + cols, required=True),
                       "unit in file": st.column_config.SelectboxColumn(
                           options=[AUTO] + all_units, required=True,
                           help="'detect' keeps the detected unit. Choose a unit to override it."),
                       "why": st.column_config.TextColumn("why detected", width="large")})
    m = ColumnMapping.from_dict(proposal.to_dict())
    problems: list[str] = []
    for _, r in edited.iterrows():
        canon, chosen = r["canonical"], (None if r["source column"] == NONE else r["source column"])
        if canon in m.ambiguities and chosen is None:
            continue
        if canon in m.ambiguities or chosen != proposal.columns.get(canon):
            m.resolve(canon, chosen)
            apply_choice_units(m, raw, canon)
        unit = r["unit in file"]
        if chosen is None or canon == TIMESTAMP or unit in (AUTO, m.units.get(canon)):
            continue
        if unit not in CONVERTERS.get(canon, {}):
            problems.append(f"{unit} is not a unit of {canon}")
            continue
        m.choices[f"unit:{canon}"] = {"chosen": unit, "candidates": [m.units.get(canon) or ""]}
        m.units[canon] = unit
        m.conversions = [c for c in m.conversions if c["canonical"] != canon]
        rec = conversion_record(canon, chosen, unit, {}, True, "unit set by the user")
        if rec:
            m.conversions.append(rec)
    m._refresh_auxiliary(cols)
    used = list(m.columns.values())
    problems += [f"`{v}` is mapped to two slots" for v in sorted({v for v in used if used.count(v) > 1})]
    if m.rejected:
        st.caption("Name matches rejected on implausible values: "
                   + "; ".join(f"`{x['column']}` as {x['canonical']} ({esc(x['reason'])})" for x in m.rejected))
    m.confirm_conversions()
    m.leakage = P.live_leakage(ds["key"], P._mapping_key(m), raw, m)
    for col, v in sorted(m.leakage.items()):
        if st.checkbox(f"`{col}` is not leakage ({', '.join(v['rule_names'])}): keep it as an ordinary column",
                       value=col in applied.leakage_overrides, key=f"leak_{rev}_{col}"):
            m.leakage_overrides.append(col)
    default_cap = ds.get("capacity") or P.assumed_capacity(raw, m)[0]
    cap = st.number_input("Rated capacity of the plant (W)", min_value=1.0, value=float(default_cap), step=5.0,
                          key=f"cap_{rev}", help="Sets the power bound and efficiency cap used by cleaning; they scale "
                                                 "from the 2010 module's 205 W.")
    problems += [x for x in m.blocking_reasons() if x != "mapping not yet confirmed"]
    for x in problems:
        st.caption(f"Still open: {x}")
    if st.button("Apply and re-run", type="primary", disabled=bool(problems), key=f"apply_{rev}"):
        m.choices["accepted"] = {"chosen": "reviewed and applied by the user", "candidates": []}
        m.confirm()
        if cap != ds.get("capacity"):
            ds["capacity_source"] = "entered by you" if ds.get("capacity") else "set by you when completing the detection"
        ds.update(mapping=m, capacity=float(cap), bundled=False, revision=ds.get("revision", 0) + 1)
        P.confirm_dataset(ds)
        st.rerun()


# --------------------------------------------------------------------------- the gate
def gate(ds: dict) -> bool:
    g, tier = ds["gate"], ds["gate"]["tier"]
    schema_ok = tier != P.SCHEMA_INVALID
    ui.tiles([ui.metric_tile("1. Schema", "valid" if schema_ok else "rejected", tone="ok" if schema_ok else "refused"),
              ui.metric_tile("2. Site", fmt.MISSING if not schema_ok else
                             ("same site" if tier == P.SAME_SITE else "different site"),
                             tone="" if not schema_ok else ("ok" if tier == P.SAME_SITE else "caution")),
              ui.metric_tile("3. Enabled", {P.SCHEMA_INVALID: "nothing", P.DIFFERENT_SITE: "clean + EDA",
                                            P.SAME_SITE: "clean + EDA + predict"}[tier])])
    if tier == P.SCHEMA_INVALID:
        states.schema_rejected(ds["name"], ds["schema_failures"], ds.get("clean_error"))
        return False
    if tier == P.DIFFERENT_SITE:
        states.different_site(g["reasons"])
    else:
        ui.notice(f"The identifier columns match the trained file and the monthly irradiance profile correlates at "
                  f"r = {fmt.num(g['corr'], 'ratio')} (threshold {fmt.num(P.SITE_GT_PROFILE_MIN_CORR, 'score')}).",
                  "ok", "ok", "Same site: full pipeline enabled")
    with st.expander("Site check details"):
        st.markdown(f"Shared identifiers: `{g['identifiers'] or 'none'}` · trained file: `{g['trained_identifiers']}` · "
                    f"overlapping months: {g['n_common_months']} · profile correlation: {fmt.num(g['corr'], 'ratio')}")
        prof = g["profile"].melt("month", var_name="dataset", value_name="mean irradiance (W/m²)")
        if not prof.empty:
            st.altair_chart(alt.Chart(prof).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("month:O", title="Month"), y=alt.Y("mean irradiance (W/m²):Q"),
                color=alt.Color("dataset:N", title=None, scale=alt.Scale(range=[token("accent"), token("prov_doc")])),
                tooltip=["month", "dataset", alt.Tooltip("mean irradiance (W/m²):Q", format=".0f")]).properties(height=220))
    return True


# --------------------------------------------------------------------------- EDA
def eda(ds: dict) -> None:
    from src.clean import derived_domain_from_report
    variant = st.segmented_control("Rows used", ["unflagged", "all"], default="unflagged", required=True,
                                   key="eda_variant",
                                   format_func={"unflagged": "Unflagged only (training rows)",
                                                "all": "All rows with Pmax"}.get)
    figs = P.eda_figures(ds["key"], variant, ds["clean"], ds["report"])
    base = figs if variant == "unflagged" else P.eda_figures(ds["key"], "unflagged", ds["clean"], ds["report"])

    def show(fid, source=figs, caption=None):
        val = source.get(fid)
        if isinstance(val, str):
            ui.notice(f"This figure cannot be drawn for this dataset ({val}).", "notice", "info")
            return
        for img in val:
            st.image(img, width="stretch")
        if caption:
            st.caption(caption)

    st.markdown("**Monthly efficiency: Pmax / Gt**")
    show("monthly_efficiency", base, "The dip in the hot months is the temperature-efficiency effect visible directly "
                                     "in measured data.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pmax against irradiance**")
        show("pmax_vs_gt", caption="Coloured by module temperature: at the same irradiance, hotter modules produce less.")
    with c2:
        st.markdown("**Correlation of permitted features and target**")
        show("correlation", caption="Columns detected as leakage are excluded.")
    st.markdown("**Average diurnal profile by month**")
    show("diurnal")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Data availability**")
        show("availability", base)
    with c4:
        st.markdown("**Irradiance distribution**")
        floor = derived_domain_from_report(ds["report"]).get("irradiance", {}).get("min")
        show("gt_distribution", base, f"The lowest irradiance in this file is {fmt.irradiance(floor)}: the derived "
                                      "validity floor." if fmt.ok(floor) else None)
    st.markdown("**Flagged rows: ratio residuals**")
    show("ratio_residuals", base)
    findings = base.get("findings")
    if isinstance(findings, list):
        st.markdown("**EDA findings**")
        st.markdown(findings[0].replace("# EDA findings (facts computed from the data)", ""))


def render() -> None:
    st.caption("Upload a dataset, or use the bundled 2010 dataset. The system detects columns, units and leakage, "
               "proceeds, and shows what it did; every decision can be corrected. Then a three-tier gate: schema, "
               "site, full pipeline.")
    source()
    ds = P.current()
    if ds is None:
        states.no_dataset("Cleaning and EDA")
        return
    if ds["gate"]["tier"] == P.MAPPING_PENDING:
        states.mapping_pending(ds["name"], [x for x in ds["mapping"].blocking_reasons()
                                            if x != "mapping not yet confirmed" and "needs confirmation" not in x])
        corrections(ds)
        return
    detection_summary(ds)
    st.subheader(f"Gate: {ds['name']}", anchor=False)
    if not gate(ds):
        return
    view = st.segmented_control("Section", ["Cleaning report", "EDA", "Downloads"], default="Cleaning report",
                                required=True, key="data_view", label_visibility="collapsed")
    if view == "Cleaning report":
        render_cleaning_report(ds["report"])
    elif view == "EDA":
        eda(ds)
    else:
        with st.container(horizontal=True):
            st.download_button("cleaning_report.json", json.dumps(dataclasses.asdict(ds["report"]), indent=2,
                                                                  default=json_default),
                               file_name="cleaning_report.json", mime="application/json", on_click="ignore")
            st.download_button("Cleaned dataset (.csv)", ds["clean"].to_csv(index=False).encode("utf-8"),
                               file_name="clean_dataset.csv", mime="text/csv", on_click="ignore")
    ui.provenance_footer(site=P.selected_site(), source=f"dataset {ds['name']}, cleaned by src.clean",
                         computed=artifacts.now())


render()
