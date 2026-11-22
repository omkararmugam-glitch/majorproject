"""Chat, the front door: the router decides whether to predict, retrieve, query the dataset or combine them."""
import streamlit as st

from app.components import agent as A
from app.components import evidence_view as E

st.caption("Ask about PV, or about the 2010 module and its data. The agent picks the tools, and every sentence "
           "opens to the evidence behind it. Predictions here use the 2010 site's models.")
E.legend()

PENDING = "agent_pending_question"


def queue(question: str) -> None:
    st.session_state[PENDING] = question


def render(turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(E.esc(turn["question"]))
    with st.chat_message("assistant"):
        kind = turn["kind"]
        if kind == "ok":
            E.answer_view(turn["out"])
            n = A.api_attempts(turn)
            st.caption("Served from the cache: 0 API calls." if n == 0 else f"{n} API call(s) used.")
        elif kind == "held_out":
            st.info("**This is a held-out test question.** It stays closed until the grading sheet is scored, so "
                    "that grading remains blind.", icon=":material/lock:")
        elif kind == "not_cached":
            st.info("**Not asked before, so it needs a live API call,** and live calls are off (no key, no quota "
                    "left, or cached-only is on). Nothing was sent.", icon=":material/cloud_off:")
        else:
            st.error("**Technical failure. This is not an abstention:** the system reached no decision.",
                     icon=":material/error:")
            st.text(turn["error"])


for t in A.turns():
    render(t)

if not A.turns():
    st.markdown("**Try one of these** (rehearsed, so they cost nothing):")
    for i, (label, question) in enumerate(A.examples()):
        st.button(f"**{label}:** {E.esc(question)}", key=f"example_{i}", on_click=queue, args=(question,),
                  type="tertiary")
else:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.page_link("pages/5_Trace.py", label="See the agent's path", icon=":material/account_tree:")
        if st.button("Clear conversation", icon=":material/delete_sweep:", type="tertiary"):
            A.turns().clear()
            st.rerun()

typed = st.chat_input("Ask a question", submit_mode="disable", max_chars=1000)
prompt = typed or st.session_state.pop(PENDING, None)
if prompt and prompt.strip():
    with st.chat_message("user"):
        st.markdown(E.esc(prompt))
    with st.chat_message("assistant"):
        with st.status(":shimmer[Routing, gathering evidence, verifying]", type="compact") as status:
            turn = A.ask(prompt.strip(), live=A.can_go_live())
            status.update(label="Done", state="complete")
    A.turns().append(turn)
    st.rerun()                # redraw from history and refresh the sidebar quota
