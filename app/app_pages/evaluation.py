"""EVALUATION: three-system comparison, ablations (n = 30), calibration, failure analysis; then the full list of
limitations (the one GET /limitations serves) and the run provenance. Read from the files the evaluation wrote;
recomputes nothing. Results are sealed until the grading sheet is scored."""
import re

import pandas as pd
import streamlit as st

from app.components import agent as A
from app.components import artifacts, ui

IMAGE = re.compile(r"^!\[[^\]]*\]\(([^)]+\.png)\)\s*$")
N30 = "n = 30 dev questions (the split the system was tuned on)"


def document(path) -> None:
    text = artifacts.read_md(path)
    if not text:
        ui.empty_state(f"{path.name} has not been written", "The analysis that writes it has not run yet.",
                       "run the Phase 7 analysis scripts.")
        return
    buf: list[str] = []
    for line in text.splitlines():
        m = IMAGE.match(line)
        if not m:
            buf.append(re.sub(r"^#{1,3} ", "##### ", line))
            continue
        if buf:
            ui.markdown_with_tables("\n".join(buf))
            buf = []
        fig = path.parent / m.group(1)
        if fig.exists():
            st.image(str(fig), width=680)
    if buf:
        ui.markdown_with_tables("\n".join(buf))


def results() -> None:
    root, sealed = artifacts.EVALUATION, artifacts.EVALUATION / "sealed"
    if not A.scored():
        ui.notice("They open here once hand_grading_scores.json exists.", "refused", "lock",
                  "Results are sealed until the grading sheet is scored")
        return
    view = st.segmented_control("Section", ["Three systems", "Ablations", "Claim-type routing", "False-premise sweep",
                                            "Calibration", "Failure analysis", "Disclosures"],
                                default="Three systems", required=True, key="eval_view", label_visibility="collapsed")
    if view == "Three systems":
        document(root / "hand_grading_scores.md")
        document(sealed / "mechanical_metrics.md")
    elif view == "Ablations":
        document(sealed / "ablations_n30.md")
        ui.note(N30)
    elif view == "Claim-type routing":
        document(sealed / "claim_type_routing_n30.md")
        ui.note(N30)
    elif view == "False-premise sweep":
        document(sealed / "a6_threshold_sweep.md")
    elif view == "Calibration":
        if (sealed / "calibration_hand.md").exists():
            document(sealed / "calibration_hand.md")
        document(sealed / "calibration_mechanical.md")
    elif view == "Failure analysis":
        document(root / "failure_analysis.md")
    else:
        document(sealed / "disclosures.md")


def limitations() -> None:
    """The canonical list, as GET /limitations returns it (same function), one line per constraint."""
    st.subheader("Limitations", anchor=False)
    for item in artifacts.limitations():
        st.markdown(f"**{item['id'].replace('_', ' ').capitalize()}.** {item['statement']}")


def provenance() -> None:
    from api.deps import pipeline_changes
    st.subheader("Run provenance", anchor=False)
    try:
        src = "src/ unchanged since" if not pipeline_changes() else "src/ CHANGED since"
    except Exception as exc:
        src = f"src/ check unavailable ({type(exc).__name__}) for"
    t = artifacts.traces_summary()
    first, last = (t["first written"].min(), t["last written"].max()) if not t.empty else (None, None)
    c = artifacts.corpus()
    rebuilt = bool(first and c["built"] and c["built"][:10] > first[:10])
    rows = [("Commit", f"{artifacts.run_commit()} ({src} it)"),
            ("Run date", f"{first[:10]} to {last[:10]}" if first else "no traces on disk"),
            ("Model version", f"{artifacts.run_model()}; conditional model "
                              f"{artifacts.model_version(artifacts.CFG.FROZEN_EVALUATION_SITE_ID).split(',')[0]} "
                              f"(the frozen evaluation ran on site {artifacts.CFG.FROZEN_EVALUATION_SITE_ID})"),
            ("Corpus version", artifacts.corpus_version() + (" (rebuilt after the run)" if rebuilt else ""))]
    ui.data_table(pd.DataFrame(rows, columns=["", "value"]))


def conformance() -> None:
    """The any-dataset conformance suite (scripts/conformance), collapsed: read from the files the suite wrote, never
    recomputed or typed here. Absent files say "not measured" and how to produce them."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "artifacts" / "conformance"
    with st.expander("Conformance: diverse solar plant datasets, with documented limits", expanded=False):
        summ_file = root / "summary.json"
        if not summ_file.exists():
            st.markdown("Not measured: the suite has not been run here. Run `python scripts/conformance/fetch_public.py`, "
                        "`make_synthetic.py`, then `run_suite.py`.")
            return
        import json
        summ = json.loads(summ_file.read_text(encoding="utf-8"))
        st.caption(f"Run {summ.get('generated_at')}, {summ.get('n_files')} files: public PVDAQ systems (CC-BY 4.0) and "
                   "synthetic files with injected defects, each scored against its own answer key. Development and "
                   "held-out files are never pooled.")
        kinds = ("mapping", "metadata", "repair", "tier", "end_to_end")
        titles = summ.get("split_titles") or [["dev", "Development files"], ["held_out", "Held-out files"]]
        for split, title in titles:
            s = (summ.get("splits") or {}).get(split) or {}
            st.markdown(f"**{title}** ({s.get('n_files', 0)} files)")
            if not s.get("n_files"):
                st.markdown("Not measured: no file in this split.")
                continue
            rows = [{"expected tier": k, "files": v["files"], **{kd: v[kd]["text"] for kd in kinds}}
                    for k, v in s["by_tier"].items()]
            ui.data_table(pd.DataFrame(rows))
            r = s["refusals"]
            ui.data_table(pd.DataFrame([(lbl, r[key]["text"]) for key, lbl in (
                ("correct_refusal", "Correct refusal"), ("false_acceptance", "False acceptance"),
                ("false_refusal", "False refusal"), ("errors", "Errors"))], columns=["measure", "value (n)"]))
            rows = [{"defect": k, "files": v["files"], **{kd: v[kd]["text"] for kd in kinds}}
                    for k, v in s["by_defect"].items()]
            if rows:
                st.markdown("By defect")
                ui.data_table(pd.DataFrame(rows))
            fc = s.get("forecast") or []
            if fc:
                def mae(x, c):
                    d = x.get(c)
                    return "not measured" if not d or d.get("mae_w") is None else f"{d['mae_w']:.3g}"
                st.markdown("Forecast error on each site's own held-out days (MAE, W)")
                ui.data_table(pd.DataFrame([{"file": x["file"], "tier": x["tier"], "state": x["state"],
                                             "held-out days": x["n_days"], "rows": x["n_rows"],
                                             "model": mae(x, "expected_w"), "PVWatts": mae(x, "pvwatts"),
                                             "persistence (step)": mae(x, "persistence_step"),
                                             "persistence (day)": mae(x, "persistence_day"),
                                             "climatology": mae(x, "climatology_hour")} for x in fc]))
        md = root / "RESULTS.md"
        if md.exists():
            st.download_button("Full results (RESULTS.md)", md.read_bytes(), file_name="conformance_RESULTS.md",
                               mime="text/markdown", key="conformance_results_md")


def render() -> None:
    results()
    limitations()
    provenance()
    st.subheader("System health", anchor=False)
    from app.components import health
    health.render()
    conformance()


render()
