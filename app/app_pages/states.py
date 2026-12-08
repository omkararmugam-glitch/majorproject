"""STATE PREVIEWS (hidden page, /states): every designed state with illustrative inputs, for a demo of the cases
that cannot be produced on demand (no site, quota used, service unreachable). Nothing here is a real result."""
import pandas as pd
import streamlit as st

from app.components import agent as A
from app.components import states, ui
from app.components import upload_chain as U
from src.config import CFG


def chain_state(title: str, steps: dict, **extra) -> None:
    ds = {"name": "plant_b.csv", "raw": pd.DataFrame({"a": range(3)}), "steps": steps, **extra}
    t, cause, action = U.current_state(ds)
    assert t == title, (t, title)
    ui.empty_state(t, cause, action)


def render() -> None:
    ui.notice("Every state below is drawn with illustrative inputs.", "caution", "caution", "Preview: not real data")
    st.subheader("1. No site registered", anchor=False)
    states.no_site()
    st.subheader("2. No dataset uploaded", anchor=False)
    states.no_dataset("EDA")
    st.subheader("3. Dataset rejected at schema validation", anchor=False)
    states.schema_rejected("plant_b.csv", [{"column": "timestamp", "problem": "14 unparseable timestamps (e.g. 31/02/2010)"},
                                           {"column": "Pmax", "problem": "negative values"}])
    st.subheader("4. Dataset valid but from a different site", anchor=False)
    states.different_site(["Identifier 'module' = 'X300' differs from the trained file's 'S20_REV205'.",
                           "Monthly mean irradiance profile correlates at r = 0.62 with the training site (threshold 0.90)."])
    st.subheader("5. Quota exhausted", anchor=False)
    q = A.quota()
    states.quota_exhausted(CFG.LLM_DAILY_CALL_LIMIT, CFG.LLM_DAILY_CALL_LIMIT, A.resets_at(q["day"]))
    st.subheader("6. API unreachable (not the quota, not cached-only)", anchor=False)
    states.api_unreachable("ConnectError: [Errno 11001] getaddrinfo failed")
    st.subheader("7. Cached answers only", anchor=False)
    states.cached_only_banner(lambda key: st.toggle("Cached answers only", value=True, key="preview_toggle",
                                                    disabled=True))
    st.subheader("8. Retrieval returned nothing above threshold", anchor=False)
    states.retrieval_empty(0.041, CFG.A2_MIN_RERANK_PROB)
    st.subheader("9. A long-running operation", anchor=False)
    # drawn without its context manager, which would mark it complete on exit: the preview stays "running"
    st.status(f"Training models for this site. {U.training_estimate(12_000)}", state="running", expanded=True)
    st.subheader("10. The upload chain", anchor=False)
    ok = {"status": "ok"}
    title, cause, action = U.current_state(None)
    ui.empty_state(title, cause, action)
    chain_state("Running: 1. Detect", {})
    chain_state("Waiting for a mapping", {"detect": {"status": "ok", "unresolved": {"power": ["Leistung", "Notiz"]}}})
    chain_state("Cleaning rejected the dataset", {"detect": ok, "confirm": ok, "clean": {
        "status": "failed", "rule": "No daylight rows", "rows": "0 (no row has irradiance above the night level)",
        "action": "correct that in the file and upload it again."}})
    chain_state("Leakage check failed", {"detect": ok, "confirm": ok, "clean": ok, "check": {
        "status": "failed", "fired": [{"test": "correlation with the target", "column": "Pdc",
                                       "reason": "|r| = 0.999 with power"}]}})
    chain_state("Stopped before 6. Train", {"detect": ok, "confirm": ok, "clean": ok, "check": ok, "explore": ok},
                stop_before="train")
    chain_state("6. Train refused", {"detect": ok, "confirm": ok, "clean": ok, "check": ok, "explore": ok,
                                     "train": {"status": "failed", "error": "Cannot train: after repair, no regime "
                                               "retains enough clean rows to calibrate an interval (best regime: "
                                               "300-600 W/m², 6 rows, needs 9). The physics chain is available and "
                                               "needs no training.",
                                               "action": "use the physics chain, or upload a longer record."}})
    chain_state("6. Train: error (not a refusal)", {"detect": ok, "confirm": ok, "clean": ok, "check": ok,
                                                    "explore": ok, "train": {
        "status": "error", "error": "PermissionError: [WinError 5] Access is denied: 'artifacts/sites/plant_b'",
        "action": "nothing was changed: the previous model version is still live. Re-run Train once the cause is "
                  "fixed."}})
    chain_state("Registered", {s: ok for s in ("detect", "confirm", "clean", "check", "explore", "train")}
                | {"register": {"status": "ok", "site_id": "plant_b"}})

render()
