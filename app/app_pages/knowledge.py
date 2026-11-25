"""KNOWLEDGE BASE: the ingestion record (every document, its status and when it arrived), a retrieval probe and
the known gaps. The probe runs local retrieval and reranking only: no LLM call."""
import pandas as pd
import streamlit as st

from app.components import activity, artifacts, fmt, states, ui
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
        ui.notice(f"Best passage {fmt.prob(best)}, above the {fmt.prob(CFG.A2_MIN_RERANK_PROB)} threshold.", "ok", "ok")
    for h in hits:
        p = h["scores"].get("rerank_prob")
        page = h.get("page_start")
        with st.expander(f"{ui.provenance_md('doc')} {fmt.prob(p)} · {h['title']}"
                         + (f", p. {page}" if page is not None else "")):
            st.html('<div class="ui-row">' + "".join(f'<span class="chip num">{ui.e(x)}</span>' for x in
                    (f"tier {h.get('tier')}", f"{h.get('publisher')}", f"{h.get('year')}",
                     "above threshold" if fmt.ok(p) and p >= CFG.A2_MIN_RERANK_PROB else "below threshold")) + "</div>")
            st.text(plain(h.get("text", "")))


def ingestion_record() -> None:
    """Every document the corpus knows of, when it arrived and its status. Rejected ones stay listed with the
    reason: a record that silently omits what failed is not a record."""
    snap = activity.corpus_snapshot()
    activity.sync_ingestions(snap)                   # first visit backfills; a rebuilt index is recorded once
    rec = activity.ingestions()
    if rec.empty:                                    # the store is unavailable: show the snapshot itself
        rec = pd.DataFrame([d | {"ts": snap["built_at"]} for d in snap["docs"]])
    indexed = rec[rec["status"] == "indexed"]
    last = str(rec["ts"].max() or "")[:16].replace("T", " ") or fmt.MISSING
    st.html(f'<div class="meta"><span class="num">{fmt.count(len(indexed))}</span> documents indexed · '
            f'<span class="num">{fmt.count(int(indexed["chunks"].sum()))}</span> chunks · corpus '
            f'<span class="num">{ui.e(snap["version"])}</span> · last ingestion <span class="num">{ui.e(last)}</span>'
            + (f' · <span class="num">{fmt.count(int((rec["status"] == "rejected").sum()))}</span> not indexed'
               if (rec["status"] == "rejected").any() else "") + "</div>")
    counts = {"index metadata": snap["n_docs_meta"], "sources.csv": snap["n_sources"], "files on disk": snap["n_files"],
              "this record": len(indexed)}
    if len({v for v in counts.values() if v is not None}) > 1:
        ui.notice("The document counts disagree: " + ", ".join(f"{k} {fmt.count(v)}" for k, v in counts.items()) + ".",
                  "caution", "caution")
    empty = [f"{name} ({code})" for code, name in artifacts.FAMILY.items() if code not in set(indexed["family"])]
    if empty:
        ui.note("Families with no indexed document: " + "; ".join(empty))
    show = rec.sort_values(["status", "family", "year"], ascending=[True, True, False])
    ui.data_table(pd.DataFrame({
        "document": show["doc_id"], "title": show["title"], "publisher": show["publisher"], "year": show["year"],
        "tier": show["tier"], "family": show["family"].map(lambda f: artifacts.FAMILY.get(f, f)), "pages": show["pages"],
        "chunks": show["chunks"], "ingested": show["ts"].map(lambda t: str(t)[:16].replace("T", " ")),
        "status": show["status"], "reason": show.get("reason", pd.Series(dtype=object)).fillna("")}),
        formats={"year": lambda v: str(int(v)), "tier": lambda v: str(int(v)), "chunks": "count", "pages": "count"},
        wide=["title", "reason"])
    ui.note("Tier 1: primary reports and handbooks · Tier 2: papers and secondary sources · ingested = when the index "
            "holding the document was built")


def render() -> None:
    c = artifacts.corpus()
    st.subheader("Ingestion record", anchor=False)
    ingestion_record()
    st.subheader("Retrieval probe", anchor=False)
    probe()
    st.subheader("Known gaps", anchor=False)
    gaps = artifacts.read_md(artifacts.KB / "known_gaps.md")
    import re
    body = gaps.split("\n", 1)[1] if gaps else "No known-gaps list."
    ui.markdown_with_tables(re.sub(r"(?m)^#{1,3} ", "##### ", body))           # the file's headings sit under this section
    ui.provenance_footer(corpus=artifacts.corpus_version(), computed=c["built"][:16].replace("T", " ") or None)


render()
