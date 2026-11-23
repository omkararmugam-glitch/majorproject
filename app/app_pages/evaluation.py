"""EVALUATION (assurance): three-system comparison, ablations (n = 30), calibration, failure analysis.
Read from the files the evaluation wrote; recomputes nothing. Sealed until the grading sheet is scored."""
import re

import streamlit as st

from app.components import agent as A
from app.components import artifacts, ui

IMAGE = re.compile(r"^!\[[^\]]*\]\(([^)]+\.png)\)\s*$")
CAVEATS = [
    "Ablations use n = 30 questions from the dev split the system was tuned on: differences are informative, levels "
    "are optimistic.",
    "The test split has 18 questions: 11 collaborator-written replacements, 6 originals drafted by the AI assistant and "
    "1 exposed original. A difference of one question is about 6 percentage points.",
    "A3 (conflicting sources) is unvalidated: two false positives and no true positive on dev. It was left enabled.",
    "The confidence score is not re-weighted: source tier and tool success barely vary.",
    "Grading is only partly blind: uncited answers are recognisably LLM-only. Relevance judgements are AI-judged.",
    "Latency is free-tier: it includes call pacing, retries and cache hits, and is not a production timing.",
]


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
    ui.provenance_footer(source=f"{artifacts.rel(path)} (written {artifacts.written(path)})", run=artifacts.run_commit())


def render() -> None:
    root, sealed = artifacts.EVALUATION, artifacts.EVALUATION / "sealed"
    st.caption("For a reviewer deciding whether to trust the system. Everything is read from the files the evaluation "
               "wrote; nothing is recomputed.")
    if not A.scored():
        ui.notice("Results show outcomes per system, which would unblind the grader. They open here by themselves once "
                  "hand_grading_scores.json exists.", "refused", "lock", "Results are sealed until the grading sheet "
                                                                         "is scored")
    else:
        view = st.segmented_control("Section", ["Three systems", "Ablations (n = 30)", "Claim-type routing (n = 30)",
                                                "False-premise sweep", "Calibration", "Failure analysis", "Disclosures"],
                                    default="Three systems", required=True, key="eval_view",
                                    label_visibility="collapsed")
        if view == "Three systems":
            document(root / "hand_grading_scores.md")
            document(sealed / "mechanical_metrics.md")
        elif view.startswith("Ablations"):
            document(sealed / "ablations_n30.md")
        elif view.startswith("Claim-type"):
            document(sealed / "claim_type_routing_n30.md")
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
    st.subheader("What these results can and cannot show", anchor=False)
    for c in CAVEATS:
        st.markdown(f"- {c}")
    ui.provenance_footer(run=f"{artifacts.run_commit()} ({artifacts.run_model()})",
                         source="artifacts/evaluation/manifest.json")


render()
