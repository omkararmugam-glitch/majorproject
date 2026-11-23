"""STATE PREVIEWS (hidden page, /states): every designed state with illustrative inputs, for a demo of the cases
that cannot be produced on demand (no site, quota used, service unreachable). Nothing here is a real result."""
import streamlit as st

from app.components import agent as A
from app.components import states, ui
from src.config import CFG


def render() -> None:
    ui.notice("Every state below is drawn with illustrative inputs. In use, each appears where its cause occurs.",
              "caution", "caution", "Preview: not real data")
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
    s = st.status(f"Training models for this site. {states.training_estimate(18_581, 341)}", state="running",
                  expanded=True)
    s.markdown("Cross-validated model comparison runs here; the label changes to done, or to refused with the "
               "reason, when it finishes.")


render()
