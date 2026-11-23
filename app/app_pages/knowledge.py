"""KNOWLEDGE BASE (workspace): documents by family, chunk counts, a retrieval probe and the known gaps.
The probe runs local retrieval and reranking only: no LLM call."""
import pandas as pd
import streamlit as st

from app.components import artifacts, fmt, states, ui
from app.components.answer import plain
from src.config import CFG


def probe() -> None:
    with st.form("probe"):
        q = st.text_input("Probe the retrieval", placeholder="e.g. how does soiling reduce PV output")
        go = st.form_submit_button("Retrieve", type="primary")
    if not (go and q.strip()):
        return
    from src.rag.rerank import search
    artifacts.retrieval_ready()
    hits = search(q.strip())
    best = max((h["scores"].get("rerank_prob", 0.0) for h in hits), default=None)
    if best is None or best < CFG.A2_MIN_RERANK_PROB:
        states.retrieval_empty(best, CFG.A2_MIN_RERANK_PROB)
    else:
        ui.notice(f"Best passage relevance {fmt.prob(best)} (threshold {fmt.prob(CFG.A2_MIN_RERANK_PROB)}): a "
                  "question like this would be answered from these passages.", "ok", "ok")
    for h in hits:
        p = h["scores"].get("rerank_prob")
        page = h.get("page_start")
        with st.expander(f"{ui.provenance_md('doc')} {fmt.prob(p)} · {h['title']}"
                         + (f", p. {page}" if page is not None else "")):
            st.html('<div class="ui-row">' + "".join(f'<span class="chip num">{ui.e(x)}</span>' for x in
                    (f"tier {h.get('tier')}", f"{h.get('publisher')}", f"{h.get('year')}",
                     "above threshold" if fmt.ok(p) and p >= CFG.A2_MIN_RERANK_PROB else "below threshold")) + "</div>")
            st.text(plain(h.get("text", "")))
    st.caption("Hybrid retrieval (dense + BM25), top 20 reranked by the cross-encoder; the top 5 are shown, as the "
               "agent sees them.")


def render() -> None:
    docs = artifacts.kb_documents()
    c = artifacts.corpus()
    ui.tiles([ui.metric_tile("Documents", fmt.count(len(docs))), ui.metric_tile("Chunks", fmt.count(c["chunks"])),
              ui.metric_tile("Families", fmt.count(docs["family"].nunique())),
              ui.metric_tile("Newest source", str(int(docs["year"].max())) if docs["year"].notna().any() else fmt.MISSING,
                             "nothing later is known")])
    st.subheader("Documents by family", anchor=False)
    st.dataframe(docs.sort_values(["family", "year"], ascending=[True, False]), hide_index=True, column_config={
        "title": st.column_config.TextColumn(width="large"),
        "year": st.column_config.NumberColumn(format="%d"), "tier": st.column_config.NumberColumn(format="%d"),
        "chunks": st.column_config.NumberColumn(format="%d")})
    st.caption("Tier 1: primary technical reports and handbooks. Tier 2: conference papers and secondary sources.")
    ui.provenance_footer(corpus=artifacts.corpus_version(), source=f"data/knowledge_base/sources.csv, embeddings "
                         f"{c['embed']}")
    st.subheader("Retrieval probe", anchor=False)
    probe()
    st.subheader("Known gaps", anchor=False)
    gaps = artifacts.read_md(artifacts.KB / "known_gaps.md")
    import re
    body = gaps.split("\n", 1)[1] if gaps else "No known-gaps list."
    st.markdown(re.sub(r"(?m)^#{1,3} ", "##### ", body))           # the file's headings sit under this section
    ui.provenance_footer(source=f"data/knowledge_base/known_gaps.md (written {artifacts.written(artifacts.KB / 'known_gaps.md')})")


render()
