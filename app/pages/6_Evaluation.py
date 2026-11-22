"""Phase 7 results, read from artifacts/evaluation/. Recomputes nothing, so it cannot diverge from the run."""
import re

import streamlit as st

from app.components import agent as A
from app.components import pipeline as P

IMAGE = re.compile(r"^!\[[^\]]*\]\(([^)]+\.png)\)\s*$")


def document(path) -> None:
    """One generated markdown file, with its figures in place."""
    if not path.exists():
        st.caption(f"`{path.name}` has not been generated.")
        return
    buf: list[str] = []
    for line in P.read_md(path).splitlines():
        m = IMAGE.match(line)
        if not m:
            buf.append(re.sub(r"^#{1,3} ", "##### ", line))
            continue
        if buf:
            st.markdown("\n".join(buf))
            buf = []
        fig = path.parent / m.group(1)
        if fig.exists():
            st.image(str(fig), width=680, alt=fig.stem.replace("_", " "))
    if buf:
        st.markdown("\n".join(buf))


st.caption("Everything here is read from the files the evaluation wrote. Nothing is recomputed.")

root = A.EVALUATION
sealed = root / "sealed"
if not A.scored():
    st.info("**Results are sealed until the grading sheet is scored.** They show outcomes per system, which would "
            "unblind the grader. They open here by themselves once `hand_grading_scores.json` exists.",
            icon=":material/lock:")
else:
    tabs = st.tabs(["Systems", "Ablations (n = 30)", "Claim-type routing (n = 30)", "False-premise sweep",
                    "Calibration", "Disclosures"])
    with tabs[0]:
        document(root / "hand_grading_scores.md")
        document(sealed / "mechanical_metrics.md")
        for name in ("corpus_hallucination_scores.json", "second_grader_agreement.json"):
            if (root / name).exists():
                st.markdown(f"##### {name.removesuffix('.json').replace('_', ' ')}")
                st.json((root / name).read_text(encoding="utf-8"))
        if (root / "failure_analysis.md").exists():
            document(root / "failure_analysis.md")
    with tabs[1]:
        document(sealed / "ablations_n30.md")
    with tabs[2]:
        document(sealed / "claim_type_routing_n30.md")
    with tabs[3]:
        document(sealed / "a6_threshold_sweep.md")
    with tabs[4]:
        if (sealed / "calibration_hand.md").exists():
            document(sealed / "calibration_hand.md")
        document(sealed / "calibration_mechanical.md")
    with tabs[5]:
        document(sealed / "disclosures.md")

st.header("Limitations", anchor=False)
st.markdown("""
- **Irradiance domain.** Nothing is predicted below 100 W/m²: the 2010 data has no samples there. Above 1500 W/m² is rejected as physically impossible; between the training maximum and that bound the value is shown with an unvalidated error.
- **One site.** One module at one inferred location, one year (2010). Accuracy elsewhere is unmeasured.
- **Forecasts need 50 minutes** of clean history before the origin. Without it the forecaster falls back to persistence and says so.
- **Day-ahead is unvalidated.** It cannot be measured on the 2010 data. The reanalysis experiment (Tier 2) is a lower bound on its error, not an estimate of it.
- **Latency is free-tier**: it includes call pacing, retries and cache hits, and is not a production timing.
- **Ablations use n = 30** questions from the dev split the system was tuned on. Differences are informative; levels are optimistic.
- **The test split has 18 questions**: 11 collaborator-written replacements, 6 originals drafted by the AI assistant, and 1 exposed original. A difference of one question is about 6 percentage points.
- **A3 (conflicting sources) is unvalidated**: two false positives and no true positive on dev. It was left enabled.
- **The confidence score is not re-weighted**: source tier and tool success barely vary.
- **Grading is only partly blind**: uncited answers are recognisably LLM-only. Relevance judgements are AI-judged.
""")
