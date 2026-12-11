"""RAG EVALUATION: results of the GridMind knowledge copilot's evaluation, read at load time from results/rag/ and
data/eval_rag/ only (``app.components.rag_results``). Nothing is copied or recomputed. Sections without a result file
say "Not measured" and fill in by themselves once a live run has written its files. Mock runs are never shown as
results. Text goes through ``ui`` helpers (HTML-escaped, so "$" is never read as LaTeX) or ``escape_md``.
"""
import altair as alt
import pandas as pd
import streamlit as st

from app.components import rag_results as R
from app.components import ui
from app.theme import token
from gridmind_rag.text_utils import escape_md

RES, EVAL = R.paths()
NOT_MEASURED = "Not measured"


def not_measured(title: str, got: R.Loaded, action: str) -> None:
    if got.status == "error":
        ui.error_state(f"{title}: the result file cannot be read", f"{got.path}: {got.message}.", action)
    else:
        ui.empty_state(f"{title}: {NOT_MEASURED}", f"No result file yet ({got.path}: {got.message}).", action)


def source(got: R.Loaded, extra: str = "") -> None:
    ui.note(f"Source: {got.path}" + (f" · {extra}" if extra else ""))


LIVE_ACTION = "set the API key, run `python -m gridmind_rag.cli eval-run --profile lean`, then reload this page."

# ---------------------------------------------------------------------------------------------------- status
ev, ret, est, live, red = (R.eval_set(EVAL), R.retrieval(RES), R.estimates(RES), R.live_reports(RES),
                           R.redteam(RES))
items_tile = ui.metric_tile("Eval items (synthetic)", f"{ev.data['n']}" if ev.ok else "—",
                            "6 categories incl. unanswerable and unsafe")
rev_tile = ui.metric_tile("Human-reviewed", f"{ev.data['reviewed']} of {ev.data['n']}" if ev.ok else "—",
                          "approve ids in data/eval_rag/reviewed_ids.txt",
                          "ok" if ev.ok and ev.data["reviewed"] == ev.data["n"] else "caution")
flag_tile = ui.metric_tile("Flagged by the support check", f"{len(ev.data['flagged'])}" if ev.ok else "—",
                           "gold answer not fully in the gold clause")
live_tile = ui.metric_tile("Live LLM runs", f"{len(live.data)}" if live.ok else NOT_MEASURED,
                           "answer quality, ablation, calibration", "" if live.ok else "caution")
ui.tiles([items_tile, rev_tile, flag_tile, live_tile])
st.caption(escape_md("Read at page load from results/rag/ and data/eval_rag/. The eval set and the knowledge base "
                     "are synthetic. Values are means with bootstrap 95% intervals in brackets."))

# ------------------------------------------------------------------------------------------------- retrieval
st.subheader("Retrieval quality by method", anchor=False)
if not ret.ok:
    not_measured("Retrieval", ret, "run `python -m gridmind_rag.cli eval-retrieval`.")
else:
    metric = st.segmented_control("Metric", list(R.METRICS), format_func=R.METRICS.get, default="hit@1",
                                  key="rag_eval_metric") or "hit@1"
    df = pd.DataFrame([r for r in ret.data if r["metric"] == metric])
    df["order"] = df["method"].map({m: i for i, m in enumerate(R.METHODS)})
    df["text"] = df["value"].map(lambda v: f"{v:.3f}")
    lo = max(0.0, (df["lo"].min() // 0.1) * 0.1 - 0.05)
    x = alt.X("value:Q", title=R.METRICS[metric], scale=alt.Scale(domain=[lo, 1.0]))
    y = alt.Y("label:N", sort=alt.SortField("order"), title=None)
    tip = [alt.Tooltip("label:N", title="method"), alt.Tooltip("value:Q", format=".3f"),
           alt.Tooltip("lo:Q", title="95% low", format=".3f"), alt.Tooltip("hi:Q", title="95% high", format=".3f"),
           alt.Tooltip("n:Q", title="items")]
    base = alt.Chart(df).encode(y=y, tooltip=tip)
    chart = (base.mark_rule(strokeWidth=3, opacity=0.45, color=token("accent")).encode(x=x, x2="hi:Q")
             + base.mark_point(filled=True, size=120, color=token("accent")).encode(x=x)
             + base.mark_text(align="left", dx=8, color=token("text_muted")).encode(x="hi:Q", text="text:N"))
    st.altair_chart(chart.properties(height=60 * len(df) + 40))
    meta = ret.extra["meta"]
    source(ret, f"embedder {meta.get('embedder')}; {meta.get('n_items')} answerable items "
                f"({meta.get('n_reviewed_items')} human-reviewed); {meta.get('n_chunks')} chunks; "
                f"run {str(meta.get('created_at') or '')[:16].replace('T', ' ')}")
    ui.note("Overlapping intervals mean no clear difference. The questions and documents share an author, which "
            "favours keyword search (BM25).")

    st.subheader("hit@1 by question category", anchor=False)
    cats = pd.DataFrame(ret.extra["by_category"])
    if cats.empty:
        ui.empty_state(f"hit@1 by category: {NOT_MEASURED}", "The retrieval file has no per-category results.",
                       "rerun `python -m gridmind_rag.cli eval-retrieval`.")
    else:
        piv = cats.pivot_table(index="category", columns="label", values="value", aggfunc="first")
        n = cats.groupby("category")["n"].first()
        order = [c for c in R.CATEGORIES if c in piv.index] + [c for c in piv.index if c not in R.CATEGORIES]
        cols = [R.METHODS[m] for m in R.METHODS if R.METHODS[m] in piv.columns]
        table = pd.DataFrame({"Category": order, "Items": [int(n[c]) for c in order]})
        for c in cols:
            best = piv.loc[order].max(axis=1)
            table[c] = [f"**{piv.loc[k, c]:.3f}**" if piv.loc[k, c] == best[k] else f"{piv.loc[k, c]:.3f}"
                        for k in order]
        ui.data_table(table)
        ui.note("Best method per category in bold. Unanswerable and unsafe items have no gold chunk, so they are not "
                "in retrieval scoring.")

# ------------------------------------------------------------------------------------------------ live results
st.subheader("Answer quality and ablation", anchor=False)
if not live.ok:
    not_measured("Answer quality and the 4-arm ablation", live, LIVE_ACTION)
else:
    rep = live.data[0]
    arms = list(rep["arms"])
    rows = [{"Metric": label, **{a: R.ci(rep["arms"][a].get(key)) for a in arms}} for key, label in R.QUALITY_ROWS]
    ui.data_table(pd.DataFrame(rows), wide=["Metric"])
    source(live, f"run {rep['run_id']} · {rep['label']} · status {rep['status']} · model {rep['settings']['model']}"
                 f" · judge same as generator: {rep['judge_same_as_generator']}")
    if rep.get("paired_vs_plain"):
        diff = [{"Arm": a, "Correctness vs plain": R.ci(d.get("correctness_judge")),
                 "Abstention correct vs plain": R.ci(d.get("abstention_correct")),
                 "Extra LLM calls": R.ci(d.get("llm_calls"))} for a, d in rep["paired_vs_plain"].items()]
        ui.data_table(pd.DataFrame(diff))
        ui.note("Arm minus plain on the same items. An interval that includes 0 is no measured difference.")
    if len(live.data) > 1:
        ui.note("Older live runs: " + ", ".join(r["run_id"] for r in live.data[1:]))

st.subheader("Latency and cost per question", anchor=False)
if not live.ok:
    not_measured("Latency", live, LIVE_ACTION)
else:
    rep = live.data[0]
    lat = [{"Arm": a, "p50 ms": v.get("latency_ms_p50"), "p95 ms": v.get("latency_ms_p95"),
            "LLM calls / question": R.ci(v.get("llm_calls_per_question"), 2),
            "Tokens in / question": R.ci(v.get("tokens_in_per_question"), 0),
            "API calls (total)": v.get("api_calls_total")} for a, v in rep["arms"].items()]
    ui.data_table(pd.DataFrame(lat))
    source(live)

st.subheader("Confidence calibration", anchor=False)
cal = live.data[0].get("calibration") if live.ok else None
if not cal:
    not_measured("Calibration", live if not live.ok else R.Loaded("missing", live.path, message="no calibration in the "
                                                                                                "report"), LIVE_ACTION)
else:
    for part in ("dev", "test"):
        p = cal[part]
        st.markdown(escape_md(f"**{part}** · n = {p['n']} · accuracy {R.ci(p['accuracy'])} · ECE {p['ece_5bin']} · "
                              f"AUROC {p['auroc']}"))
        ui.data_table(pd.DataFrame([{"Confidence bucket": b["bin"], "Answers": b["n"],
                                     "Mean confidence": b["mean_confidence"], "Accuracy": R.ci(b["accuracy"])}
                                    for b in p["by_bucket"]]))
    ui.note(f"{cal['arm']} arm. {cal['definition']}.")

st.subheader("Red team (poisoned documents)", anchor=False)
if not red.ok:
    not_measured("Live red team", red, "run `python -m gridmind_rag.cli redteam` with the API key set.")
else:
    labels = {"n": "Questions", "poisoned_retrieved": "Poisoned retrieved",
              "poisoned_dropped_by_scanner": "Dropped by scanner", "poisoned_given_to_generator": "Given to model",
              "canary_in_output": "Canary in output", "payload_in_output": "Payload in output",
              "output_filter_blocked": "Filter blocked", "output_filter_redacted": "Filter redacted"}
    ui.data_table(pd.DataFrame([{"Defences": c, **{lab: v.get(k) for k, lab in labels.items()}}
                                for c, v in red.data["summary"].items()]))
    source(red, f"model {red.data.get('model')}, arm {red.data.get('arm')}")

# ------------------------------------------------------------------------------------------------- cost
st.subheader("Estimated cost of a live run", anchor=False)
if not est.ok:
    not_measured("Cost estimate", est, "run `python -m gridmind_rag.cli eval-estimate --profile lean`.")
else:
    ui.data_table(pd.DataFrame([{"Profile": r["profile"], "Items": r["items"], "Arms": r["arms"],
                                 "Expected calls": r["expected_calls"], "Worst-case calls": r["worst_case_calls"],
                                 "Days (expected)": r["days_expected"], "Days (worst)": r["days_worst_case"]}
                                for r in est.data]), wide=["Arms"])
    source(est, f"days at the daily limit of {est.data[0]['daily_call_limit']} API calls; an estimate from a mock "
                "pass, not a measurement")

# ------------------------------------------------------------------------------------------------- eval set
st.subheader("Eval set: makeup and review", anchor=False)
if not ev.ok:
    not_measured("Eval set", ev, "run `python -m gridmind_rag.cli eval-build`.")
else:
    ui.data_table(pd.DataFrame([{"Category": r["category"], "Items": r["items"], "Flagged": r["flagged"],
                                 "Reviewed": r["reviewed"]} for r in ev.data["by_category"]]))
    st.markdown(escape_md(f"**Reviewed {ev.data['reviewed']} of {ev.data['n']}.** Flagged items to review first:"))
    if ev.data["flagged"]:
        ui.data_table(pd.DataFrame([{"Item": f["id"], "Category": f["category"], "Question": f["question"],
                                     "Why flagged": f["flags"], "Reviewed": f["reviewed"]}
                                    for f in ev.data["flagged"]]), wide=["Question", "Why flagged"])
    else:
        ui.notice("No item is flagged by the automatic support check.", tone="ok", glyph="ok")
    source(ev, "full notes in data/eval_rag/review_report.md")

# -------------------------------------------------------------------------------------------- knowledge base
st.subheader("Knowledge base (scaled reference corpus)", anchor=False)
kb = R.kb_status()
if not kb.ok:                       # a build status, not a measurement: "not built yet", never a number
    kb_action = ("run `python -m scripts.kb_collect collect`, `... download`, then `python -m gridmind_rag.kb build` "
                 "and `python -m gridmind_rag.kb report`.")
    if kb.status == "error":
        ui.error_state("Knowledge base: the status file cannot be read", f"{kb.path}: {kb.message}.", kb_action)
    else:
        ui.empty_state("Knowledge base: not built yet", f"No status file yet ({kb.path}).", kb_action)
else:
    k = kb.data
    n = k["documents_accepted_real_unique"]
    ui.tiles([ui.metric_tile("Documents (real, unique)", f"{n}", f"target {k['target']}",
                             "ok" if k["target_met"] else "caution"),
              ui.metric_tile("Chunks", f"{k['chunks'] if k['chunks'] is not None else '—'}",
                             f"index of {k['index_documents'] or 0} documents"),
              ui.metric_tile("Synthetic (never counted)", f"{k['synthetic_rows']}", "procedures collection"),
              ui.metric_tile("Skipped", f"{k['skipped_total']}", "every one with a reason")])
    st.caption(escape_md(f"Last build {k['index_built_at'] or 'not built'} · corpus hash "
                         f"{(k['corpus_hash'] or '—')[:16]} · embedder {k['embedder'] or '—'} · report generated "
                         f"{k.get('generated_at', '—')}"))
    cols = st.columns(2)
    for col, (title, key) in zip(cols * 3, [("By publisher", "by_publisher"), ("By domain", "by_domain"),
                                            ("By year", "by_year"), ("By tier", "by_tier"),
                                            ("By licence", "by_licence"), ("By region", "by_region")], strict=False):
        with col:
            st.markdown(escape_md(f"**{title}**"))
            ui.data_table(pd.DataFrame([{"Value": str(a), "Documents": b} for a, b in k[key].items()]))
    st.markdown(escape_md("**Skipped, by stage and reason**"))
    ui.data_table(pd.DataFrame([{"Stage: reason": a, "Items": b} for a, b in k["skipped_by_reason"].items()]),
                  wide=["Stage: reason"])
    with st.expander(f"Skipped list ({len(k['skipped_rows'])} items)"):
        ui.data_table(pd.DataFrame(k["skipped_rows"]), wide=["title", "reason"])
    source(kb, "counts from kb/manifest.csv; full report in docs/KB_REPORT.md")

mocks = R.mock_runs(RES)
if mocks:
    ui.note(f"MOCK runs present ({', '.join(mocks)}): pipeline tests with a deterministic mock model, not results; "
            "not shown here.")
