"""Render a ``CleaningReport`` and ``EvaluationResult`` objects consistently.

Pure presentation: every number comes from the report object produced by
``src.clean.clean`` or from persisted evaluation results.
"""
from __future__ import annotations

import calendar

import altair as alt
import pandas as pd
import streamlit as st

from app.components import pipeline  # noqa: F401  (puts the project root on sys.path)
from src.clean import R_NULL_TARGET, R_RATIO_HIGH, R_RATIO_LOW, R_STUCK, R_TEMP_INVERSION
from src.config import CFG
from src.contracts import CleaningReport, EvaluationResult

RULE_PLAIN = {
    R_NULL_TARGET: "Pmax is missing because the I-V tracer was offline. Instrument outage, not random "
                   "missingness; the value is never imputed.",
    R_RATIO_HIGH: "Pmax/Gt is far above what this module temperature allows (robust z > threshold or above the "
                  "physical cap). Usually a pyranometer/module mismatch during fast-moving cloud.",
    R_RATIO_LOW: "Pmax/Gt is far below expectation for this module temperature. Suspected fault, soiling or shading.",
    R_TEMP_INVERSION: "Module colder than the air at midday (10:00–16:59), which cannot happen in sunlight. "
                      "Morning inversions (06–08) are legitimate and not flagged.",
    R_STUCK: f"At least {CFG.STUCK_SENSOR_MIN_COLUMNS} environmental sensors repeat the previous sample exactly: "
             "a frozen logger.",
    "any_flag_total": "Rows carrying at least one flag (a row can break several rules).",
}


def _rule_plain(rule: str) -> str:
    if rule.startswith("bound_violation:"):
        col = rule.split(":", 1)[1]
        lo, hi = CFG.bounds_by_column().get(col, (None, None))
        return f"{col} outside its physical plausibility bounds [{lo}, {hi}]."
    return RULE_PLAIN.get(rule, "")


def _note(report: CleaningReport, rule: str) -> dict:
    return next((n for n in report.notes if isinstance(n, dict) and n.get("rule") == rule), {})


def render_cleaning_report(report: CleaningReport) -> None:
    excluded = report.rows_out - report.rows_trainable
    with st.container(horizontal=True):
        st.metric("Rows in", f"{report.rows_in:,}", border=True)
        st.metric("Rows out", f"{report.rows_out:,}", border=True,
                  help="Flag, never delete: every input row is kept.")
        st.metric("Trainable", f"{report.rows_trainable:,}", border=True)
        st.metric("Excluded from training", f"{excluded:,}",
                  f"{100 * excluded / max(report.rows_out, 1):.2f} % of rows", delta_color="off", border=True)

    st.info(f"**{excluded:,} of {report.rows_out:,} rows are excluded from training and evaluation** because "
            "they carry at least one quality flag (table below). They remain in the cleaned dataset with a "
            f"`quality_flag` explaining why. {report.duplicate_rows_removed} exact duplicate rows were removed.",
            icon=":material/filter_alt:")

    st.subheader("Flags by rule")
    rows = [{"rule": k, "rows flagged": v, "what it means": _rule_plain(k)}
            for k, v in report.flagged_counts.items() if k != "any_flag_total"]
    rows.append({"rule": "any flag (total)", "rows flagged": report.flagged_counts.get("any_flag_total", excluded),
                 "what it means": RULE_PLAIN["any_flag_total"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={"what it means": st.column_config.TextColumn(width="large")})

    nt = _note(report, R_NULL_TARGET)
    outage = bool(nt.get("all_electrical_null_simultaneously")) and len(nt.get("electrical_columns_checked", [])) > 1
    st.markdown(f"**Missing target:** {report.null_target_rows} rows have no measured power"
                + (f" across {len(nt.get('distinct_days', []))} days in {nt.get('n_runs', '?')} contiguous runs"
                   if nt else "")
                + (". Every electrical channel is missing at once while the weather sensors keep recording: an "
                   "**instrument outage**, not random missingness." if outage else ".")
                + " The target is never imputed.")

    st.subheader("Columns dropped")
    drop = _note(report, "drop_columns")
    ev = drop.get("evidence", {})
    def _why(c: str) -> str:
        e = ev.get(c, {})
        if e.get("why") == "constant":
            return f"constant ({e.get('value', '?')!r})"
        return e.get("why", drop.get("reason", ""))
    st.dataframe(pd.DataFrame([{"column": c, "reason": _why(c)} for c in report.columns_dropped]), hide_index=True)
    leak = _note(report, "leakage_columns_retained_in_file")
    if leak and leak.get("columns"):
        st.caption("Kept in the file for audit only, never used as features (detected automatically as leakage):")
        st.dataframe(pd.DataFrame([{"column": c, "rules": ", ".join(leak.get("detected_by", {}).get(c, [])),
                                    "why": leak.get("reasons", {}).get(c, "")} for c in leak["columns"]]),
                     hide_index=True, column_config={"why": st.column_config.TextColumn(width="large")})

    st.subheader("Monthly coverage")
    cov = pd.DataFrame({"month": [calendar.month_abbr[int(m)] for m in report.monthly_coverage],
                        "month_num": [int(m) for m in report.monthly_coverage],
                        "distinct days": list(report.monthly_coverage.values())})
    chart = alt.Chart(cov).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("month:N", sort=alt.SortField("month_num"), title=None),
        y=alt.Y("distinct days:Q", title="Distinct days observed"),
        tooltip=["month", "distinct days"]).properties(height=220)
    st.altair_chart(chart)

    st.subheader("Detected gaps")
    missing = [g for g in report.gaps if g["kind"] == "missing_days"]
    intraday = [g for g in report.gaps if g["kind"] == "intraday"]
    c1, c2 = st.columns(2)
    with c1:
        n_days = sum(int(g["duration"].split()[0]) for g in missing)
        st.markdown(f"**Missing days:** {n_days} days in {len(missing)} runs")
        if missing:
            st.dataframe(pd.DataFrame([{"first missing": g["start"], "last missing": g["end"],
                                        "length": g["duration"]} for g in missing]), hide_index=True, height=220)
    with c2:
        if intraday:
            mins = [int(g["duration"].split()[0]) for g in intraday]
            longest = intraday[mins.index(max(mins))]
            st.markdown(f"**Within-day gaps:** {len(intraday)} gaps longer than {CFG.INTRADAY_GAP_MINUTES} min; "
                        f"longest {max(mins)} min ({longest['start'][:16]} → {longest['end'][11:16]}).")
        else:
            st.markdown("**Within-day gaps:** none.")
        gaps_note = _note(report, "gaps")
        if gaps_note.get("caveat"):
            st.caption(gaps_note["caveat"].capitalize())


def evaluation_frame(results: list[EvaluationResult], prefix: str, metric: str = "mae") -> pd.DataFrame:
    """Stratified metric table (rows = strata with ``prefix``, columns = models)."""
    data = {}
    n = {}
    for r in results:
        for k, v in r.by_regime.items():
            if k.startswith(prefix):
                data.setdefault(k, {})[r.model_name] = v.get(metric)
                n[k] = v.get("n")
    df = pd.DataFrame.from_dict(data, orient="index")
    df.insert(0, "n", pd.Series(n))
    df.index.name = "stratum"
    return df


def render_evaluation(results: list[EvaluationResult], prefix: str, metric: str = "mae") -> None:
    st.dataframe(evaluation_frame(results, prefix, metric).style.format(precision=2, na_rep="—"))
