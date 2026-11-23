"""ASK: one conversational surface. Forecasts, explanations, dataset and knowledge questions all enter here; the
router decides what runs. Answer, then evidence beneath each sentence, then the trace drawer on the answer."""
import streamlit as st

from app.components import agent as A
from app.components import artifacts, states, ui
from app.components.answer import answer_view, esc, trace_drawer
from src.config import CFG

PENDING = "agent_pending_question"


def queue(question: str) -> None:
    st.session_state[PENDING] = question


def ask_live(turn: dict) -> None:
    A.set_cached_only(False)
    A.turns().remove(turn)
    queue(turn["question"])


def failure(turn: dict) -> None:
    """A technical failure, by its actual cause; never shown as the system's answer."""
    kind = A.failure_kind(turn["error"])
    if kind == "quota":
        q = turn.get("quota") or A.quota()
        states.quota_exhausted(q["limit"] - q["left"], q["limit"], A.resets_at(q["day"]))
    elif kind == "provider_quota":
        states.provider_quota(turn["error"][:160])
    else:
        states.api_unreachable(turn["error"][:160])


def render_turn(i: int, turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(esc(turn["question"]))
    kind = turn["kind"]
    if kind == "ok":
        with st.chat_message("assistant"):
            answer_view(turn["out"])
            n = A.api_attempts(turn)
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("Open trace", key=f"trace_{i}_{turn['at']}", type="tertiary",
                             help="Routing, nodes executed, claims and verdicts, retries, timing. Escape closes it."):
                    trace_drawer(turn, n)
                st.caption("Served from the cache: 0 API calls." if n == 0 else f"{n} API call(s) used.")
            ui.provenance_footer(site=CFG.DEFAULT_SITE_ID, model=artifacts.model_version(CFG.DEFAULT_SITE_ID),
                                 corpus=artifacts.corpus_version(), source=f"LLM {CFG.LLM_MODEL}",
                                 computed=ui.fmt.stamp(turn["at"]))
        return
    if kind == "held_out":
        ui.system_notice("This is a held-out test question. It stays closed until the grading sheet is scored, so "
                         "that grading remains blind.", "lock")
    elif kind == "not_cached":
        cause = turn["blocked"]
        ui.system_notice(f"{A.blocked_message(cause, turn['quota'])} Nothing was sent.", "offline")
        if cause == "cached_only":
            st.button("Turn it off and ask this", key=f"ask_live_{i}_{turn['at']}", on_click=ask_live, args=(turn,))
    else:
        failure(turn)


def render() -> None:
    status = A.quota()
    blocked = A.blocker(status)
    if blocked == "cached_only":
        states.cached_only_banner(A.cached_only_toggle)
    elif blocked == "no_key":
        states.no_key()
    elif blocked == "quota":
        states.quota_exhausted(status["limit"] - status["left"], status["limit"], A.resets_at(status["day"]))

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Ask about PV, or about the 2010 module and its data. The router picks the tools; every sentence "
                   "opens to the evidence behind it.")
        if blocked != "cached_only":
            A.cached_only_toggle("cached_only_top")
        if A.turns() and st.button("Clear conversation", type="tertiary"):
            A.turns().clear()
            st.rerun()
    ui.legend()

    for i, t in enumerate(A.turns()):
        render_turn(i, t)

    if not A.turns():
        st.markdown("**Try one of these** (asked before, so they cost nothing):")
        for i, (label, question) in enumerate(A.examples()):
            st.button(f"{label}: {question}", key=f"example_{i}", on_click=queue, args=(question,), type="tertiary")

    typed = st.chat_input("Ask a question" + (" (cached answers only)" if blocked else ""), key="question",
                          submit_mode="disable", max_chars=1000)
    prompt = typed or st.session_state.pop(PENDING, None)
    if prompt and prompt.strip():
        with st.chat_message("user"):
            st.markdown(esc(prompt))
        with st.chat_message("assistant"):
            with st.status("Routing, gathering evidence, verifying", state="running") as s:
                turn = A.ask(prompt.strip(), live=blocked is None)
                turn.update(blocked=blocked, quota=status)
                s.update(label="Done", state="complete")
        A.turns().append(turn)
        st.rerun()


render()
