"""ASK (landing page): one conversational surface. Forecasts, explanations, dataset and knowledge questions all
enter here; the router decides what runs. Answer, then evidence beneath each sentence, then the trace drawer.

The sidebar holds the question history (app.components.activity): selecting a past question reopens it from the
store, with its evidence and trace, without re-running anything."""
import streamlit as st

from app.components import activity, fmt
from app.components import agent as A
from app.components import artifacts, states, ui
from app.components import sitekey as K
from app.components.answer import answer_view, esc, trace_drawer
from src.config import CFG

PENDING = "agent_pending_question"
HISTORY_OPEN = "history_open_query"
SESSION_FIRST = "activity_session_first_query"
OUTCOME_MARK = {"answered": "verified", "partial": "partial"}


# --------------------------------------------------------------------------- history (sidebar)
def outcome_marker(row: dict) -> str:
    if row["outcome"] == "abstained":
        return (row.get("abstain_code") or "abstained").split("_")[0]
    return OUTCOME_MARK.get(row["outcome"], row["outcome"])


def _short(text: str, n: int = 48) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def open_history(qid: int) -> None:
    st.session_state[HISTORY_OPEN] = qid


def clear_history() -> None:
    activity.clear_queries()
    st.session_state.pop(HISTORY_OPEN, None)


def history_sidebar() -> None:
    st.session_state.setdefault(SESSION_FIRST, activity.last_query_id() + 1)
    rows = activity.recent_queries(limit=50)
    with st.sidebar:
        with st.expander(f"Question history ({len(rows)}{'+' if len(rows) == 50 else ''})"):
            for r in rows:
                st.button(f"**{outcome_marker(r)}** · {fmt.stamp(r['ts'])[5:]} · {esc(_short(r['question']))}",
                          key=f"hist_{r['id']}", on_click=open_history, args=(r["id"],), type="tertiary",
                          help=esc(r["question"]))
            if rows:
                with st.popover("Clear history", use_container_width=True):
                    st.markdown(f"Delete all {fmt.count(len(rows))}{'+' if len(rows) == 50 else ''} stored questions? "
                                "Performance-model runs, forecasts and the corpus record are kept.")
                    st.button("Delete question history", type="primary", key="clear_history", on_click=clear_history)


def reopened() -> None:
    """A past turn, read from the store. Nothing is re-run; no call is spent."""
    qid = st.session_state.get(HISTORY_OPEN)
    if qid is None:
        return
    turn = activity.load_turn(qid)
    if turn is None:
        st.session_state.pop(HISTORY_OPEN, None)
        return
    row = turn["row"]
    with st.container(border=True, key=f"history_view_{qid}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            ui.system_notice(f"Reopened from history: asked {fmt.stamp(row['ts'])}. Read from the store, not re-run: "
                             "0 API calls.", "clock")
            if st.button("Close", key="history_close", type="tertiary"):
                st.session_state.pop(HISTORY_OPEN, None)
                st.rerun()
        with st.chat_message("user"):
            st.markdown(esc(turn["question"]))
        with st.chat_message("assistant"):
            answer_view(turn["out"], turn["question"])
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("Open trace", key=f"history_trace_{qid}", type="tertiary"):
                    trace_drawer(turn, int(row["calls"] or 0))
            ui.provenance_footer(site=row["site_id"], model=row["model_version"], corpus=row["corpus_version"],
                                 run=f"{fmt.count(row['calls'])} API calls when asked, 0 reopening",
                                 computed=fmt.stamp(row["ts"]))


def queue(question: str) -> None:
    st.session_state[PENDING] = question


def ask_live(turn: dict) -> None:
    A.set_cached_only(False)
    A.turns().remove(turn)
    queue(turn["question"])


def failure(turn: dict) -> None:
    """A technical failure, by its actual cause; never shown as the system's answer."""
    if turn["kind"] in ("failure", "tool_error"):           # not the API: the answering pipeline or a tool failed
        from app.components import failure as F
        step = "a tool the question needed" if turn["kind"] == "tool_error" else "the answering pipeline"
        F.show("This question could not be answered", f"Ask: {step}", turn.get("error") or "unknown error",
               "Nothing was recorded as an answer or an abstention: it is in the error log only. The history, the "
               "registered sites and their models are unchanged.", "ask again; if it fails the same way, the error "
               "above names the cause.")
        return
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
            answer_view(turn["out"], turn["question"])
            n = A.api_attempts(turn)
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("Open trace", key=f"trace_{i}_{turn['at']}", type="tertiary",
                             help="Routing, nodes executed, claims and verdicts, retries, timing. Escape closes it."):
                    trace_drawer(turn, n)
            sid = turn["out"].get("site_id") or "none (shared corpus only)"
            ui.provenance_footer(site=sid, model=artifacts.model_version(turn["out"]["site_id"])
                                 if turn["out"].get("site_id") else "none",
                                 corpus=artifacts.corpus_version(), run=f"{n} API calls",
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
    history_sidebar()
    status = A.quota()
    blocked = A.blocker(status)
    if blocked == "cached_only":
        states.cached_only_banner(A.cached_only_toggle)
    elif blocked == "no_key":
        states.no_key()
    elif blocked == "quota":
        states.quota_exhausted(status["limit"] - status["left"], status["limit"], A.resets_at(status["day"]))

    with st.container(horizontal=True, vertical_alignment="center"):
        if blocked != "cached_only":
            A.cached_only_toggle("cached_only_top")
        if A.turns() and st.button("Clear conversation", type="tertiary"):
            A.turns().clear()
            st.rerun()
    ui.legend()
    reopened()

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
                sel = K.selected_site() if K.has_selection() else None
                turn = A.ask(prompt.strip(), live=blocked is None, site_id=sel)
                turn.update(blocked=blocked, quota=status)
                s.update(label="Done", state="complete")
        # completed questions -> history; technical failures -> the error log, never an abstention
        activity.record_turn(turn, site_id=(turn.get("out") or {}).get("site_id"), model_version=CFG.LLM_MODEL,
                             corpus_version=artifacts.corpus_version())
        A.turns().append(turn)
        st.rerun()


render()
