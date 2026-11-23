"""RUN LOG (assurance): what ran, when, against which commit, with what budget.
Counts and times only: no outcome, cost or latency per evaluated system (those are results, sealed until scored)."""
import streamlit as st

from app.components import artifacts, fmt, ui


def render() -> None:
    from api.deps import RUN_COMMIT, pipeline_changes
    try:
        changed = pipeline_changes()
        same = "yes" if not changed else "NO: " + ", ".join(changed)
    except Exception as exc:
        same = f"unknown ({type(exc).__name__})"
    ui.tiles([ui.metric_tile("Evaluated commit", artifacts.run_commit(), "every Phase 7 trace was produced here"),
              ui.metric_tile("Pipeline unchanged since", RUN_COMMIT, f"src/ files identical: {same}",
                             tone="ok" if same == "yes" else "caution"),
              ui.metric_tile("Model", artifacts.run_model(), "temperature 0"),
              ui.metric_tile("Retries after failures", fmt.count(sum(artifacts.errors_summary().values())),
                             "503s re-run on the same commit")])
    st.subheader("Evaluation runs on disk", anchor=False)
    t = artifacts.traces_summary()
    if t.empty:
        ui.empty_state("No evaluation traces", "artifacts/evaluation/traces is empty.", "run scripts/run_phase7.py.")
    else:
        ui.data_table(t, formats={"traces": "count"})
    st.caption("One trace per question and configuration. Outcomes stay in the traces until the sheet is scored.")
    ui.provenance_footer(source="artifacts/evaluation/traces, manifest.json", run=artifacts.run_commit())

    st.subheader("LLM calls by run and day", anchor=False)
    calls = artifacts.call_log_by_run()
    if calls.empty:
        ui.empty_state("No calls logged", "The call log is empty.", "nothing to do.")
    else:
        ui.data_table(calls.rename(columns={"day": "UTC day"}),
                      formats={"api_attempts": "count", "cache_hits": "count", "errors": "count"})
    st.caption("Grouped by run family (phase, dev or test, demo, API), never by evaluated system. Cache hits cost "
               "nothing.")
    ui.provenance_footer(source=f"{artifacts.rel(artifacts.CFG.LLM_CALL_LOG)} "
                         f"(written {artifacts.written(artifacts.CFG.LLM_CALL_LOG)})")

    st.subheader("Daily budget", anchor=False)
    ui.data_table(artifacts.budget_by_day(), formats={"API attempts": "count", "limit": "count"})
    ui.provenance_footer(source=f"{artifacts.rel(artifacts.CFG.LLM_BUDGET_FILE)} "
                         f"(written {artifacts.written(artifacts.CFG.LLM_BUDGET_FILE)})")


render()
