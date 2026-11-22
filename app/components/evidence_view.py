"""The glass box: how one agent answer is rendered, with its whole evidence trail.

Provenance colours are fixed here and used everywhere: DOC blue, DATA green, MODEL violet, TOOL orange.
An abstention is a result, so it gets its own neutral card and is never styled as an error. A technical
failure is the opposite and is never styled as an abstention.

Everything that comes from the LLM or from a document is escaped: it is text, never markup.
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from app.components.prediction_card import OOD_PLAIN, fmt_w
from src.contracts import HARD_OOD_REASONS, OODReason

PROVENANCE = {"doc": ("DOC", "blue", ":material/description:"), "data": ("DATA", "green", ":material/table_chart:"),
              "model": ("MODEL", "violet", ":material/model_training:"), "tool": ("TOOL", "orange", ":material/build:")}
NO_WORLD_CLAIM = ("META", "gray", ":material/info:")
VERDICT = {"SUPPORTED": (":material/check_circle:", "supported"), "UNSUPPORTED": (":material/do_not_disturb_on:", "not supported"),
           "CONTRADICTED": (":material/cancel:", "contradicted"), "EXEMPT": (":material/remove:", "nothing to verify")}
ABSTENTION_TITLE = {
    "A1_OUT_OF_DISTRIBUTION": "Outside the model's validated domain",
    "A2_INSUFFICIENT_EVIDENCE": "The evidence does not cover this",
    "A3_CONFLICTING_SOURCES": "The sources disagree",
    "A4_UNVERIFIABLE_CLAIM": "The draft could not be verified",
    "A5_OUT_OF_SCOPE": "Outside this system's scope",
    "A6_FALSE_PREMISE": "The question's premise is not supported",
}
COMPONENT_LABEL = {
    "verification_pass_rate": "Claims verified", "citation_correctness": "Citations that support their claim",
    "retrieval_relevance": "Retrieval relevance", "prediction_reliability": "Prediction reliability",
    "supporting_breadth": "Independent supporting documents", "source_quality": "Source tier",
    "tool_success": "Tools ran without error",
}


def plain(text) -> str:
    """Display only: PDF symbol-font bullets (private-use code points) are shown as ordinary bullets."""
    return re.sub("[\ue000-\uf8ff]", "\u2022", str(text or ""))


def esc(text) -> str:
    """Plain text inside markdown: no links, images, directives, HTML or LaTeX from model / document text."""
    s = re.sub(r"\s+", " ", plain(text)).strip()
    s = re.sub(r"([\\`*_\[\]$<>|~#!])", r"\\\1", s)
    s = re.sub(r":(?=[A-Za-z])", r"\\:", s)           # :material/..: and :red[..] directives
    return re.sub(r"^([-+=])", r"\\\1", s)


def provenance(etype: str | None) -> tuple[str, str, str]:
    return PROVENANCE.get(etype or "", NO_WORLD_CLAIM)


def badge_md(etype: str | None) -> str:
    label, color, _ = provenance(etype)
    return f":{color}-badge[{label}]"


def legend() -> None:
    with st.container(horizontal=True):
        for label, color, icon in (*PROVENANCE.values(), NO_WORLD_CLAIM):
            st.badge(label, color=color, icon=icon)


def model_state(raw: dict) -> str:
    """in_domain | soft | hard | fallback | unavailable, from the structured fields only."""
    if {x for x in raw.get("ood_reasons", [])} & {x.value for x in HARD_OOD_REASONS}:
        return "hard"
    if raw.get("predicted_pmax") is None:
        return "unavailable"
    if raw.get("used_fallback"):
        return "fallback"
    return "in_domain" if raw.get("in_domain") else "soft"


def _reason_text(code: str) -> str:
    try:
        return OOD_PLAIN.get(OODReason(code), code)
    except ValueError:
        return code


# --------------------------------------------------------------------------- evidence items
def prediction(e: dict) -> None:
    """The three prediction states. A hard rejection never shows a predicted number."""
    raw = e["raw"]
    state = model_state(raw)
    with st.container(border=True):
        st.markdown(f"{badge_md('model')} **{esc(e['evidence_id'])}** {esc(e['source_ref'])}")
        if state in ("hard", "unavailable"):
            st.error("**Rejected: no prediction.** The input is outside the model's validity domain, so no number "
                     "is reported." if state == "hard" else "**No prediction is available for this request.**",
                     icon=":material/block:")
            for code in raw.get("ood_reasons", []):
                if code != "none":
                    st.markdown(f"- {_reason_text(code)}")
            return
        if state == "in_domain":
            st.success("**In domain**: inputs are inside the training coverage.", icon=":material/check_circle:")
        elif state == "soft":
            st.warning("**Caution: outside training coverage (soft out-of-domain).** The value is shown; its error "
                       "estimate is unvalidated."
                       + (" `expected_mae_extrapolated = True`" if raw.get("expected_mae_extrapolated") else ""),
                       icon=":material/warning:")
            for code in raw.get("ood_reasons", []):
                if code != "none":
                    st.markdown(f"- {_reason_text(code)}")
        else:
            st.warning("**Fallback**: the trained model was not applied (persistence is shown).", icon=":material/history:")
        with st.container(horizontal=True):
            st.metric("Predicted power", fmt_w(raw.get("predicted_pmax")), border=True)
            iv = raw.get("prediction_interval")
            st.metric("90 % interval", f"{iv[0]:.1f} – {iv[1]:.1f} W" if iv else "not available", border=True)
            mae = raw.get("expected_mae")
            st.metric("Expected error, extrapolated" if raw.get("expected_mae_extrapolated") else "Expected error (MAE)",
                      f"±{mae:.1f} W" if mae is not None else "not available", border=True)


def attribution(raw: dict) -> None:
    a = raw.get("attribution")
    if not a or model_state(raw) in ("hard", "unavailable"):
        return
    st.markdown(f"**Shapley attribution**, relative to an average prediction of {a['base_value']:.1f} W")
    st.table({k: f"{v:+.1f} W" for k, v in a["attributions"].items()},
             alt="Shapley contribution of each input group in watts")
    st.caption("Module and air temperature are correlated, so only their combined effect is computed. "
               "Attributions describe the model; they are not physical causes.")


def evidence_item(e: dict) -> None:
    raw = e.get("raw") or {}
    st.markdown(f"{badge_md(e['type'])} **{esc(e['evidence_id'])}** {esc(e['source_ref'])}")
    if e["type"] == "doc":
        page = raw.get("page_start")
        bits = [f"document `{raw.get('doc_id', '')}`"]
        if page is not None:
            bits.append(f"page {page}" + (f"-{raw['page_end']}" if raw.get("page_end", page) != page else ""))
        if e.get("tier"):
            bits.append(f"tier {e['tier']}")
        if e.get("retrieval_score") is not None:
            bits.append(f"reranker {e['retrieval_score']:.3f}")
        st.caption(" · ".join(bits))
        st.text(plain(e["content"]))
    elif e["type"] == "model":
        call = raw.get("call") or {}
        st.caption("The model call")
        st.code(f"{call.get('tool', 'prediction')}({', '.join(f'{k}={v!r}' for k, v in call.get('args', {}).items())})",
                language="python", wrap_lines=True)
        if model_state(raw) in ("hard", "unavailable"):
            st.markdown("No number was returned.")
        else:
            st.text(plain(e["content"]))
        attribution(raw)
    elif e["type"] == "data":
        st.caption("The query, re-executed by the verifier")
        st.code(str(raw.get("query")), language="python", wrap_lines=True)
        st.text(plain(e["content"]))
    else:
        st.text(plain(e["content"]))


# --------------------------------------------------------------------------- sentences and claims
def verdict_for(sentence: dict, answer: dict) -> dict | None:
    for att in reversed(answer.get("attempts") or []):
        for claim, verdict in zip(att["claims"], att["verdicts"]):
            if claim["text"] == sentence["text"]:
                return verdict
    return None


def support_of(sentence: dict, verdict: dict | None) -> list[str]:
    """Evidence ids that back the sentence; for an exempt sentence, none."""
    if sentence.get("verdict") == "EXEMPT":
        return []
    joint = (verdict or {}).get("support_ids") or []
    return list(dict.fromkeys(i for i in (joint or [sentence.get("supported_by")]) if i))


def sentence_view(sentence: dict, answer: dict) -> None:
    by_id = {e["evidence_id"]: e for e in answer["evidence"]}
    v = verdict_for(sentence, answer)
    ids = support_of(sentence, v)
    types = list(dict.fromkeys(by_id[i]["type"] for i in ids if i in by_id)) or [None]
    icon, word = VERDICT.get(sentence.get("verdict", ""), (":material/help:", "unknown"))
    with st.expander(f"{' '.join(badge_md(t) for t in types)} {esc(sentence['text'])}"):
        line = f"{icon} **Verification: {word}**"
        if ids:
            line += f" by {', '.join(ids)}"
        if v:
            line += f" · {v['method'].replace('_', ' ')}"
            if v.get("score"):
                line += f" · score {v['score']:.2f}"
        elif sentence.get("method") == "verbatim_quote":
            line += f" · verbatim quote · contradicts the premise at {sentence.get('premise_contradiction', 0):.2f}"
        st.markdown(line)
        if v and v.get("detail"):
            st.caption(esc(v["detail"]))
        # only a document premise adds anything: DATA and MODEL evidence is printed in full just below
        if v and v.get("premise") and sentence.get("verdict") == "SUPPORTED" and "doc" in types:
            st.caption("What the verifier checked this sentence against:")
            st.text(plain(v["premise"]))
        cited = list(sentence.get("evidence_ids") or [])
        for i in dict.fromkeys([*ids, *(cited if ids else [])]):
            if i in by_id:
                evidence_item(by_id[i])
        if not ids:
            st.caption("A statement about what the evidence covers. It makes no claim about the world, so there is "
                       "nothing to verify.")


def claims_table(attempt: dict) -> None:
    rows = [{"claim": c["text"], "type": c["type"], "cites": ", ".join(c["cited"]),
             "verdict": v["verdict"], "evidence": ", ".join(v.get("support_ids") or [v.get("evidence_id") or ""]),
             "score": v.get("score"), "method": v.get("method", ""), "detail": v.get("detail", "")}
            for c, v in zip(attempt["claims"], attempt["verdicts"])]
    if not rows:
        st.caption("This draft made no claims.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Claims of this draft with their verdicts and evidence",
                 column_config={"claim": st.column_config.TextColumn(width="large"),
                                "score": st.column_config.NumberColumn(format="%.2f")})


def confidence_view(conf: dict) -> None:
    if not conf or "score" not in conf:
        return
    with st.expander(f"Confidence **{conf['score']:.2f} {conf['bucket']}**: see the breakdown",
                     icon=":material/speed:"):
        weights = conf.get("weights_used", {})
        rows = [{"component": COMPONENT_LABEL.get(k, k), "value": c["value"],
                 "weight used": f"{weights[k]:.3f}" if weights.get(k) is not None else "-", "applies": "yes" if c["applies"] else "no", "basis": c.get("detail", "")}
                for k, c in conf["components"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Confidence components, values and weights",
                     column_config={"value": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                    "weight used": st.column_config.TextColumn(alignment="right"),
                                    "basis": st.column_config.TextColumn(width="large")})
        st.caption("Computed from measured signals; the LLM is never asked how confident it is. For an abstention "
                   "the score mostly reflects retrieval, not whether abstaining was right.")


def abstention_card(answer: dict) -> None:
    code = answer.get("abstain_code") or ""
    a = answer.get("abstention") or {}
    with st.container(border=True):
        st.markdown(f"#### :material/pan_tool: {ABSTENTION_TITLE.get(code, 'Abstained')}")
        with st.container(horizontal=True):
            st.badge("Abstained", color="gray", icon=":material/pan_tool:")
            st.badge(code, color="gray")
            if a.get("route"):
                st.badge(f"decided by {a['route'].replace('_', ' ')}", color="gray")
        sentences = answer.get("final_sentences") or []
        if code == "A6_FALSE_PREMISE" and sentences:
            st.markdown("The system rejected the premise instead of explaining it. What the evidence says:")
        else:
            st.markdown(esc(answer.get("abstain_reason")))
            if sentences:
                st.caption("Statements that could be made safely (not an answer to the question):")
        for s in sentences:
            sentence_view(s, answer)
        if a.get("needed"):
            st.markdown(f"**What would be needed:** {esc(a['needed'])}")
        shown = {i for s in sentences for i in (s.get("evidence_ids") or [])}
        partial = [p for p in a.get("partial_evidence") or [] if p["evidence_id"] not in shown]
        if partial:
            with st.expander("Evidence that was found", icon=":material/search:"):
                for p in partial:
                    st.markdown(f"{badge_md(p['type'])} **{esc(p['evidence_id'])}** {esc(p['source_ref'])}")
                    # a hard rejection's model statement is fine here: it contains no predicted number
                    st.text(plain(p["excerpt"]))


# --------------------------------------------------------------------------- one turn
def answer_view(out: dict) -> None:
    a = out["answer"]
    caps = out["routing"].get("capabilities") or []
    names = {"PREDICTION": "predict", "RAG": "retrieve", "DATA_QUERY": "query the dataset"}
    st.markdown(f":material/alt_route: The router chose to **{' + '.join(names[c] for c in caps) or 'use no tool'}**")
    if out["routing"].get("rationale"):
        st.caption(esc(out["routing"]["rationale"]))
    for e in a["evidence"]:
        if e["type"] == "model":
            prediction(e)
    for err in out.get("tool_errors") or []:
        st.warning(f"**A required tool did not run.** {esc(err)}", icon=":material/build:")

    if a["status"] == "abstained":
        if any(e["type"] == "model" and model_state(e["raw"]) not in ("hard", "unavailable") for e in a["evidence"]):
            st.caption("The predicted value above is the tool's raw output. The system abstained, so it is not given "
                       "as an answer.")
        abstention_card(a)
    else:
        if a.get("partial"):
            st.badge("Partial answer", color="gray", icon=":material/incomplete_circle:")
            if a.get("missing"):
                st.markdown(f"**Not covered:** {esc(a['missing'])}")
        for s in a["final_sentences"]:
            sentence_view(s, a)

    if a.get("abstain_code") == "A5_OUT_OF_SCOPE":
        # the score is computed (src.confidence) but measures nothing here: no evidence was used and no claim made
        st.caption("No confidence score: the question was declined before any evidence was used.")
    else:
        confidence_view(a.get("confidence") or {})
    attempts = a.get("attempts") or []
    if attempts:
        n = sum(len(t["claims"]) for t in attempts)
        with st.expander(f"Every claim checked ({n}, in {len(attempts)} draft{'s' if len(attempts) > 1 else ''}), "
                         "including removed ones", icon=":material/fact_check:"):
            for i, att in enumerate(attempts, 1):
                st.markdown(f"**Draft {i}**: {'passed' if att['passes'] else 'failed'} verification")
                claims_table(att)
