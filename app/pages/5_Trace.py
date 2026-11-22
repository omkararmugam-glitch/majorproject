"""The agent's path for the last query: routing, nodes executed, evidence, verdicts, retries, latency."""
from datetime import datetime

import pandas as pd
import streamlit as st

from app.components import agent as A
from app.components import evidence_view as E

turn = A.last_traced()
if turn is None:
    st.info("Ask a question first. This page shows the path the agent took for the last one.",
            icon=":material/account_tree:")
    st.page_link("pages/0_Ask.py", label="Go to the chat", icon=":material/forum:")
    st.stop()

out = turn["out"]
trace, routing, answer = out["trace"], out["routing"], out["answer"]
st.markdown(f"**Question:** {E.esc(turn['question'])}")
st.caption(f"Asked {datetime.fromtimestamp(turn['at']):%H:%M:%S}")
if turn["kind"] != "ok":
    st.warning("This run did not complete (an LLM call was not available). The path up to that point is shown.",
               icon=":material/cloud_off:")

with st.container(horizontal=True):
    st.metric("Route", routing.get("route") or "none", border=True)
    st.metric("Outcome", "partial" if answer.get("partial") else answer["status"], border=True)
    st.metric("Retries", out["retries"], border=True)
    st.metric("Total", f"{out['total_s']:.2f} s", border=True)
    st.metric("API calls", A.api_attempts(turn), border=True)

st.subheader("Routing decision", anchor=False)
with st.container(border=True):
    st.markdown(f"**Rationale:** {E.esc(routing.get('rationale') or 'none given')}")
    args = {k: routing.get(k) for k in ("tool_call", "data_query") if routing.get(k)}
    if args:
        st.caption("Arguments the router read from the question, after the grounding check")
        st.json(args)
    for err in routing.get("grounding_errors") or []:
        st.warning(f"Grounding refused an argument: {E.esc(err)}", icon=":material/rule:")

st.subheader("Path through the graph", anchor=False)
EDGES = (("router", "prediction", 1), ("router", "rag", 1), ("router", "data_query", 1), ("router", "precheck", 1),
         ("prediction", "precheck", 0), ("rag", "precheck", 0), ("data_query", "precheck", 0),
         ("precheck", "synthesis", 0), ("synthesis", "verification", 0), ("verification", "decision", 0),
         ("decision", "finalize", 1), ("decision", "rag", 1), ("decision", "abstain", 1))
ran = {t["node"] for t in trace if not t.get("skipped")}
skipped = {t["node"] for t in trace if t.get("skipped")} - ran
nodes = dict.fromkeys(n for a, b, _ in EDGES for n in (a, b))
dot = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];']
for n in nodes:
    fill, ink, note = (("#2a78d6", "#ffffff", "") if n in ran else
                       ("#f0efec", "#0b0b0b", "\\n(passed through)") if n in skipped else ("#ffffff", "#898781", ""))
    dot.append(f'"{n}" [label="{n}{note}", fillcolor="{fill}", fontcolor="{ink}", color="#898781"];')
dot += [f'"{a}" -> "{b}" [color="#898781", style={"dashed" if c else "solid"}];' for a, b, c in EDGES]
st.graphviz_chart("\n".join([*dot, "}"]), alt="Agent graph with the executed nodes highlighted")
st.caption("Filled blue: executed. Grey: passed through without work. White: not taken. Dashed edges are the only "
           "two decision points, the router and the decision node.")

steps = pd.DataFrame([{"step": i, "node": t["node"], "latency_s": t["latency_s"],
                       "what happened": ", ".join(f"{k}={v}" for k, v in t.items()
                                                  if k not in ("node", "latency_s") and v not in (None, [], ""))}
                      for i, t in enumerate(trace, 1)])
st.dataframe(steps, hide_index=True, alt="Each executed step with its latency",
             column_config={"latency_s": st.column_config.ProgressColumn(
                 "latency (s)", min_value=0, max_value=max(0.001, float(steps["latency_s"].max())), format="%.3f"),
                 "what happened": st.column_config.TextColumn(width="large")})
st.caption("Free-tier latency. A cached LLM call takes about 0 s, so this is not a production timing.")

st.subheader(f"Evidence gathered ({len(answer['evidence'])})", anchor=False)
for e in answer["evidence"]:
    with st.expander(f"{E.badge_md(e['type'])} {E.esc(e['evidence_id'])} {E.esc(e['source_ref'])}"):
        E.evidence_item(e)
if not answer["evidence"]:
    st.caption("No evidence was gathered.")

st.subheader("Claims and verdicts", anchor=False)
for i, att in enumerate(answer.get("attempts") or [], 1):
    st.markdown(f"**Draft {i}**: {'passed' if att['passes'] else 'failed, so retried or abstained'}")
    E.claims_table(att)
if not answer.get("attempts"):
    st.caption("No draft: a pre-synthesis gate decided, so no synthesis call was made.")

if turn["calls"]:
    st.subheader("LLM calls", anchor=False)
    st.dataframe(pd.DataFrame([{k: c[k] for k in ("purpose", "cached", "api_attempts", "tokens_in", "tokens_out", "latency_s")}
                               for c in turn["calls"]]), hide_index=True, alt="LLM calls made for this question")
