"""One agent answer, with progressive disclosure:

1. the answer: each sentence carries the provenance badge of the evidence behind it;
2. evidence opens BENEATH the sentence it supports (passage, page, tier and score; the attribution; the call);
3. the full trace opens in a drawer on that answer (``trace_drawer``, a dialog: Escape closes it).

Components: ``evidence_block``, ``claim_row``, ``confidence_panel``, ``abstention_card``, ``answer_view``,
``trace_drawer``. An abstention is a result: slate, never an error style. Everything that comes from the LLM or a
document is escaped: it is text, never markup.
"""
from __future__ import annotations

import re
from datetime import datetime

import pandas as pd
import streamlit as st

from app.components import fmt, ui
from app.components.prediction_card import OOD_PLAIN, _reason, prediction_card, state_of
from app.theme import token

RECENT = re.compile(r"\b(latest|newest|recent(ly)?|current(ly)?|today|nowadays|this year)\b", re.IGNORECASE)
RECENT_YEAR = re.compile(r"\b(20\d\d)\b")
VERDICT_WORD = {"SUPPORTED": "supported", "UNSUPPORTED": "not supported", "CONTRADICTED": "contradicted",
                "EXEMPT": "nothing to verify",
                # interval verifier (prediction v2): weaker than "supported", never an error
                "NOT_REFUTED": "not refuted", "REFUTED": "refuted", "A7_NO_VALID_INTERVAL": "no valid interval"}
NOT_REFUTED_LINE = ("consistent with the model's prediction interval at 90 %; the model cannot distinguish claims "
                    "closer than its own uncertainty")
ABSTENTION_TITLE = {
    "A1_OUT_OF_DISTRIBUTION": "Outside the model's validated domain",
    "A2_INSUFFICIENT_EVIDENCE": "The evidence does not cover this",
    "A3_CONFLICTING_SOURCES": "The sources disagree",
    "A4_UNVERIFIABLE_CLAIM": "The draft could not be verified",
    "A5_OUT_OF_SCOPE": "Outside this system's scope",
    "A6_FALSE_PREMISE": "The question's premise is not supported",
    "A7_NO_VALID_INTERVAL": "Too few comparable observations to check this number",
    "A8_INPUT_DATA_REJECTED": "The input data did not survive cleaning",
}
COMPONENT_LABEL = {
    "verification_pass_rate": "Claims verified", "citation_correctness": "Citations that support their claim",
    "retrieval_relevance": "Retrieval relevance", "prediction_reliability": "Prediction reliability",
    "supporting_breadth": "Independent supporting documents", "source_quality": "Source tier",
    "tool_success": "Tools ran without error",
}
CAPABILITY = {"PREDICTION": "predict", "RAG": "retrieve", "DATA_QUERY": "query the dataset"}


def plain(text) -> str:
    """Display only: PDF symbol-font bullets (private-use code points) are shown as ordinary bullets."""
    return re.sub("[-]", "•", str(text or ""))


def esc(text) -> str:
    """Plain text inside markdown: no links, images, directives, HTML or LaTeX from model / document text."""
    s = re.sub(r"\s+", " ", plain(text)).strip()
    s = re.sub(r"([\\`*_\[\]$<>|~#!])", r"\\\1", s)
    s = re.sub(r":(?=[A-Za-z])", r"\\:", s)
    return re.sub(r"^([-+=])", r"\\\1", s)


# --------------------------------------------------------------------------- evidence
def evidence_block(ev: dict) -> None:
    """A passage with document, page, tier and reranker score; or the model call and attribution; or the query."""
    raw = ev.get("raw") or {}
    st.html(f'<div class="ui-row">{ui.provenance_badge(ev["type"])}<b>{ui.e(ev["evidence_id"])}</b>'
            f'<span>{ui.e(plain(ev["source_ref"]))}</span></div>')
    if ev["type"] == "doc":
        page = raw.get("page_start")
        bits = []
        if page is not None:
            bits.append(f"page {page}" + (f"–{raw['page_end']}" if raw.get("page_end", page) != page else ""))
        if ev.get("tier"):
            bits.append(f"tier {ev['tier']}")
        if fmt.ok(ev.get("retrieval_score")):
            bits.append(f"reranker {fmt.prob(ev['retrieval_score'])}")
        if bits:
            st.html('<div class="ui-row">' + "".join(f'<span class="chip num">{ui.e(b)}</span>' for b in bits) + "</div>")
        st.text(plain(ev["content"]))
    elif ev["type"] == "model":
        call = raw.get("call") or {}
        st.caption("The model call")
        st.code(f"{call.get('tool', 'prediction')}({', '.join(f'{k}={v!r}' for k, v in call.get('args', {}).items())})",
                language="python", wrap_lines=True)
        if state_of(raw) in ("hard", "unavailable"):
            st.markdown("No number was returned.")
        else:
            st.text(plain(ev["content"]))
            attribution(raw)
        if (raw.get("_target") or {}).get("echo"):              # what the request resolved to, echoed back
            st.caption(f"Resolved: {raw['_target']['echo']}")
        from app.components.prediction_card import cleaning_record
        cleaning_record(raw.get("_cleaning"))                    # the inputs' cleaning record: DATA evidence
    elif ev["type"] == "data":
        st.caption("The query, re-executed by the verifier")
        st.code(str(raw.get("query")), language="python", wrap_lines=True)
        st.text(plain(ev["content"]))
    else:
        st.text(plain(ev["content"]))


def attribution(raw: dict) -> None:
    a = raw.get("attribution")
    if not a:
        return
    st.markdown(f"**Shapley attribution**, relative to an average prediction of {fmt.power(a['base_value'])}")
    ui.data_table(pd.DataFrame([{"input group": k, "contribution (W)": v} for k, v in a["attributions"].items()]),
                  formats={"contribution (W)": lambda v: f"{v:+.1f}"})
    ui.note("Temperatures are attributed jointly; attributions describe the model, not physical causes.")


# --------------------------------------------------------------------------- claims
def _verdict_for(sentence: dict, answer: dict) -> dict | None:
    for att in reversed(answer.get("attempts") or []):
        for claim, verdict in zip(att["claims"], att["verdicts"]):
            if claim["text"] == sentence["text"]:
                return verdict
    return None


def _support(sentence: dict, verdict: dict | None) -> list[str]:
    if sentence.get("verdict") == "EXEMPT":
        return []
    joint = (verdict or {}).get("support_ids") or []
    return list(dict.fromkeys(i for i in (joint or [sentence.get("supported_by")]) if i))


def claim_row(claim: dict, verdict: dict | None = None, by_id: dict | None = None) -> None:
    """Text, type, verdict and the specific evidence that supports it."""
    v = verdict or {}
    shown = v.get("strength") or claim.get("verdict") or v.get("verdict", "")   # strength: the interval verdict
    word = VERDICT_WORD.get(shown, "unknown")
    ids = v.get("support_ids") or ([claim.get("supported_by")] if claim.get("supported_by") else [])
    meta = [f'<span class="verdict-{ui.e(shown)}">{ui.e(word) if shown == "NOT_REFUTED" else f"<b>{ui.e(word)}</b>"}</span>',
            f'<span class="chip">{ui.e(claim.get("type") or v.get("type") or "claim")}</span>']
    if ids:
        meta.append(f"by {ui.e(', '.join(i for i in ids if i))}")
    if v.get("method"):
        meta.append(ui.e(v["method"].replace("_", " ")))
    if fmt.ok(v.get("score")):
        meta.append(f'<span class="num">score {fmt.score(v["score"])}</span>')
    if shown == "NOT_REFUTED":
        meta.append(f'<span class="meta">{ui.e(NOT_REFUTED_LINE)}</span>')
    st.html('<div class="ui-row">' + " · ".join(meta) + "</div>")
    if v.get("detail"):
        st.caption(esc(v["detail"].split("uncertainty. ", 1)[-1] if shown == "NOT_REFUTED" else v["detail"]))


def sentence_view(sentence: dict, answer: dict) -> None:
    """Level 1 and 2: the sentence with its badge; its evidence opens beneath it."""
    by_id = {e["evidence_id"]: e for e in answer["evidence"]}
    v = _verdict_for(sentence, answer)
    ids = _support(sentence, v)
    kinds = list(dict.fromkeys(by_id[i]["type"] for i in ids if i in by_id)) or [None]
    weak = " *(not refuted)*" if (v or {}).get("strength") == "NOT_REFUTED" else ""   # weaker than supported
    with st.expander(f"{' '.join(ui.provenance_md(k) for k in kinds)} {esc(sentence['text'])}{weak}"):
        claim_row(sentence, v, by_id)
        if v and v.get("premise") and sentence.get("verdict") == "SUPPORTED" and "doc" in kinds:
            st.caption("What the verifier checked this sentence against:")
            st.text(plain(v["premise"]))
        for i in dict.fromkeys([*ids, *((sentence.get("evidence_ids") or []) if ids else [])]):
            if i in by_id:
                evidence_block(by_id[i])
        if not ids:
            st.caption("A statement about what the evidence covers. It makes no claim about the world, so there is "
                       "nothing to verify.")


def claims_table(attempt: dict) -> None:
    rows = [{"claim": c["text"], "type": c["type"], "verdict": v.get("strength") or v["verdict"],
             "evidence": ", ".join(i for i in (v.get("support_ids") or [v.get("evidence_id") or ""]) if i),
             "score": v.get("score") if fmt.ok(v.get("score")) else None, "method": v.get("method", "")}
            for c, v in zip(attempt["claims"], attempt["verdicts"])]
    if not rows:
        st.caption("This draft made no claims.")
        return
    ui.data_table(pd.DataFrame(rows), formats={"score": "score"}, wide=["claim"])


# --------------------------------------------------------------------------- confidence
def confidence_panel(conf: dict) -> None:
    """Score, bucket and, always, the component breakdown: the score is never shown alone."""
    if not conf or "score" not in conf:
        return
    weights = conf.get("weights_used", {})
    with st.container(border=True):
        ui.tiles([ui.metric_tile("Confidence", fmt.score(conf["score"]), conf.get("bucket", ""))])
        rows = [{"component": COMPONENT_LABEL.get(k, k), "value": c["value"] if c.get("applies") else None,
                 "weight": weights.get(k), "basis": c.get("detail", "")} for k, c in conf["components"].items()]
        ui.data_table(pd.DataFrame(rows), formats={"value": "score", "weight": "ratio"}, bars={"value": (0, 1)},
                      wide=["basis"])


# --------------------------------------------------------------------------- abstention
def horizon_note(question: str) -> str:
    """The corpus publication horizon, on an insufficient-evidence abstention about something it may postdate."""
    from app.components.artifacts import limit
    newest = limit("corpus_publication_horizon").get("newest_source_year")
    years = [int(y) for y in RECENT_YEAR.findall(question or "")]
    if newest and (RECENT.search(question or "") or any(y > newest for y in years)):
        return f"The documents run to {newest}; nothing later is known."
    return ""


def abstention_card(answer: dict, question: str = "") -> None:
    """Reason code, explanation, partial evidence and what would be needed. Slate: a refusal is a result."""
    code = answer.get("abstain_code") or ""
    a = answer.get("abstention") or {}
    chips = [code] + ([f"decided by {a['route'].replace('_', ' ')}"] if a.get("route") else [])
    with ui.card("refused"):
        ui.card_head(ABSTENTION_TITLE.get(code, "Abstained"), "refused", chips=chips)
        sentences = answer.get("final_sentences") or []
        if code == "A6_FALSE_PREMISE" and sentences:
            st.markdown("The system rejected the premise instead of explaining it. What the evidence says:")
        else:
            st.markdown(esc(answer.get("abstain_reason")))
            if sentences:
                st.caption("Statements that could be made safely (not an answer to the question):")
        for s in sentences:
            sentence_view(s, answer)
        gate = (answer.get("gates") or {}).get("retrieval") or {}
        if code == "A2_INSUFFICIENT_EVIDENCE" and fmt.ok(gate.get("max_rerank_prob")):
            from src.config import CFG
            st.html(f'<div class="meta">Best passage relevance <span class="num">{fmt.prob(gate["max_rerank_prob"])}'
                    f'</span>, below the threshold <span class="num">{fmt.prob(CFG.A2_MIN_RERANK_PROB)}</span>: '
                    "retrieval found nothing relevant enough to answer from.</div>")
        det = a.get("detail") or {}
        if code == "A7_NO_VALID_INTERVAL" and det.get("ess_threshold"):
            ess = [x for x in det.get("ess") or [] if fmt.ok(x)]
            st.html(f'<div class="meta">Effective calibration sample size '
                    f'<span class="num">{ui.e(", ".join(f"{x:.1f}" for x in ess) or fmt.MISSING)}</span>, below the '
                    f'<span class="num">{det["ess_threshold"]:g}</span> needed for a '
                    f'<span class="num">{fmt.pct(det.get("level"))}</span> interval.</div>')
        if code == "A2_INSUFFICIENT_EVIDENCE" and horizon_note(question):
            ui.note(horizon_note(question))
        if a.get("needed"):
            st.markdown(f"**What would be needed:** {esc(a['needed'])}")
        shown = {i for s in sentences for i in (s.get("evidence_ids") or [])}
        partial = [p for p in a.get("partial_evidence") or [] if p["evidence_id"] not in shown]
        if partial:
            with st.expander("Evidence that was found"):
                for p in partial:
                    st.html(f'<div class="ui-row">{ui.provenance_badge(p["type"])}<b>{ui.e(p["evidence_id"])}</b>'
                            f'<span>{ui.e(plain(p["source_ref"]))}</span></div>')
                    st.text(plain(p["excerpt"]))


# --------------------------------------------------------------------------- one turn
def answer_view(out: dict, question: str = "") -> None:
    a = out["answer"]
    caps = out["routing"].get("capabilities") or []
    st.html(f'<div class="meta">The router chose to <b>{ui.e(" + ".join(CAPABILITY[c] for c in caps) or "use no tool")}'
            f'</b>.</div>')
    for e in a["evidence"]:
        if e["type"] == "model":
            prediction_card(e["raw"], title=e["evidence_id"])
    for err in out.get("tool_errors") or []:
        ui.notice(f"A required tool did not run. {err}", "caution", "caution")

    if a["status"] == "abstained":
        if any(e["type"] == "model" and state_of(e["raw"]) not in ("hard", "unavailable") for e in a["evidence"]):
            st.caption("The predicted value above is the tool's raw output. The system abstained, so it is not given "
                       "as an answer.")
        abstention_card(a, question)
    else:
        if a.get("partial"):
            ui.notice(a.get("missing") or "", "caution", "caution", "Partial answer: part of the question is not covered")
        for s in a["final_sentences"]:
            sentence_view(s, a)

    if a.get("abstain_code") != "A5_OUT_OF_SCOPE":
        confidence_panel(a.get("confidence") or {})


# --------------------------------------------------------------------------- the trace drawer
EDGES = (("router", "prediction", 1), ("router", "rag", 1), ("router", "data_query", 1), ("router", "precheck", 1),
         ("prediction", "precheck", 0), ("rag", "precheck", 0), ("data_query", "precheck", 0),
         ("precheck", "synthesis", 0), ("synthesis", "verification", 0), ("verification", "decision", 0),
         ("decision", "finalize", 1), ("decision", "rag", 1), ("decision", "abstain", 1))


def _graph(trace: list) -> str:
    ran = {t["node"] for t in trace if not t.get("skipped")}
    skipped = {t["node"] for t in trace if t.get("skipped")} - ran
    nodes = dict.fromkeys(n for a, b, _ in EDGES for n in (a, b))
    acc, surf, mute, txt, border = (token(k) for k in ("accent", "surface", "text_muted", "text", "border"))
    dot = ["digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
           'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];']
    for n in nodes:
        fill, ink, edge, note = ((acc, token("ground"), acc, "") if n in ran else
                                 (surf, txt, border, "\\n(passed through)") if n in skipped else (surf, mute, border, ""))
        dot.append(f'"{n}" [label="{n}{note}", fillcolor="{fill}", fontcolor="{ink}", color="{edge}"];')
    dot += [f'"{a}" -> "{b}" [color="{mute}", style={"dashed" if c else "solid"}];' for a, b, c in EDGES]
    return "\n".join([*dot, "}"])


@st.dialog("Agent trace", width="large")
def trace_drawer(turn: dict, api_attempts: int) -> None:
    """Routing rationale, nodes executed, claims and verdicts, retries, per-node timing. Escape closes it."""
    out = turn["out"]
    trace, routing, answer = out["trace"], out["routing"], out["answer"]
    st.markdown(f"**{esc(turn['question'])}**")
    st.caption(f"Asked {datetime.fromtimestamp(turn['at']):%H:%M:%S}")
    ui.tiles([ui.metric_tile("Route", routing.get("route") or "none"),
              ui.metric_tile("Outcome", "partial" if answer.get("partial") else answer["status"]),
              ui.metric_tile("Retries", fmt.count(out["retries"])),
              ui.metric_tile("Total", fmt.seconds(out["total_s"])),
              ui.metric_tile("API calls", fmt.count(api_attempts), "0 = served from the cache")])
    st.markdown("**Routing decision**")
    st.markdown(f"Rationale: {esc(routing.get('rationale') or 'none given')}")
    args = {k: routing.get(k) for k in ("tool_call", "data_query") if routing.get(k)}
    if args:
        st.caption("Arguments the router read from the question, after the grounding check")
        st.json(args)
    for err in routing.get("grounding_errors") or []:
        ui.notice(f"Grounding refused an argument: {err}", "caution", "caution")
    st.markdown("**Path through the graph**")
    st.graphviz_chart(_graph(trace))
    steps = pd.DataFrame([{"step": i, "node": t["node"], "latency (s, free tier)": t["latency_s"],
                           "what happened": ", ".join(f"{k}={v}" for k, v in t.items()
                                                      if k not in ("node", "latency_s") and v not in (None, [], ""))}
                          for i, t in enumerate(trace, 1)])
    ui.data_table(steps, formats={"latency (s, free tier)": "seconds", "step": "count"}, wide=["what happened"])
    st.markdown(f"**Evidence gathered ({len(answer['evidence'])})**")
    for ev in answer["evidence"]:
        with st.expander(f"{ui.provenance_md(ev['type'])} {esc(ev['evidence_id'])} {esc(ev['source_ref'])}"):
            evidence_block(ev)
    st.markdown("**Claims and verdicts**")
    for i, att in enumerate(answer.get("attempts") or [], 1):
        st.markdown(f"Draft {i}: {'passed' if att['passes'] else 'failed, so retried or abstained'}")
        claims_table(att)
    if not answer.get("attempts"):
        st.caption("No draft: a pre-synthesis gate decided, so no synthesis call was made.")
    if turn["calls"]:
        st.markdown("**LLM calls**")
        ui.data_table(pd.DataFrame([{k: c[k] for k in ("purpose", "cached", "api_attempts", "tokens_in", "tokens_out")}
                                    for c in turn["calls"]]))


__all__ = ["abstention_card", "answer_view", "claim_row", "confidence_panel", "esc", "evidence_block", "plain",
           "trace_drawer", "OOD_PLAIN", "_reason"]
