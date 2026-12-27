"""Offline, disk-backed solar literature search with stable document and passage citations."""
from contextlib import closing
from dataclasses import asdict
import json
import re
import sqlite3
from gridmind_rag.kb import cache_dir
from gridmind_rag.text_utils import content_tokens


def library_path():
    return cache_dir() / "solar_library.sqlite"


def revision():
    try:
        p = library_path()
        return str(p), p.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def connect():
    return closing(sqlite3.connect(library_path().as_uri() + "?mode=ro", uri=True))


def counts():
    with connect() as db:
        return dict(db.execute("SELECT topic,count(*) FROM docs GROUP BY topic ORDER BY topic"))


def passage(row):
    meta, text, seq, page = row
    m = json.loads(meta)
    uid = m["id"]
    cid = uid + (f" p.{page}" if page else "") + f"#{seq}"
    m.update(asset_type="solar", collection="reference", synthetic=False, current=True,
             version=str(m["year"]), effective_date="", superseded_by=None, poisoned=False,
             url=m["source_url"], source_path="solar/" + uid)
    # The extractive assistant and verifier reserve line one for the source title.
    text = " ".join(m["title"].split()) + "\n" + text
    return dict(chunk_id=cid, doc_id=uid, meta=m, page=page, text=text, clauses=[], tokens=len(text.split()))


SELECT = """SELECT d.meta, passages.body, l.seq, l.page FROM passages
            JOIN locations l ON l.rowid=passages.rowid JOIN docs d ON d.id=l.id """


def bibliography_only(text):
    years = len(re.findall(r"\b(?:19|20)\d{2}\.", text))
    links = len(re.findall(r"https?://|\bdoi\b", text, re.I))
    return bool(re.match(r"^\s*(references|bibliography)\s*(?:\n|$)", text, re.I)
                or (years >= 3 and links >= 2))


def search(query, k=6, topic=None, filters=None):
    terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+", " ".join(content_tokens(query)))))[:12]
    skip = {"say", "show", "tell", "research", "published", "studies", "explain", "papers", "documents", "literature"}
    terms = [t for t in terms if t not in skip]
    if re.search(r"\bpv\b", query, re.I):
        terms.append("pv")
    seen, out = set(), []
    with connect() as db:
        if not terms and not query.strip():
            # Read only the selected document IDs before opening the full-text table.
            ids = db.execute("SELECT id FROM docs WHERE ? IS NULL OR topic=? ORDER BY id LIMIT ?",
                             (topic, topic, k))
            return [passage(db.execute(SELECT + "WHERE l.id=? AND l.seq=1", row).fetchone())
                    for row in ids]
        if not terms:
            return []
        # Prefer complete lexical matches. Broaden only when the question has too many constraints.
        for op in (" AND ", " OR "):
            expr = op.join(f'"{w}"' for w in terms)
            rows = db.execute(SELECT + """WHERE passages MATCH ? AND (? IS NULL OR d.topic=?)
                              ORDER BY bm25(passages, 6.0, 1.0), l.rowid LIMIT ?""",
                              (expr, topic, topic, max(40, k * 10)))
            for row in rows:
                if bibliography_only(row[1]):
                    continue
                c = passage(row)
                if c["doc_id"] in seen or (filters and not filters.allows(c["meta"])):
                    continue
                out.append(c)
                seen.add(c["doc_id"])
                if len(out) == k:
                    return out
            if out or len(terms) == 1:
                break
    return out


class SolarIndex:
    """Use a small memory footprint even for tens of thousands of full-text passages."""
    def __init__(self, settings):
        self.settings = settings
        with connect() as db:
            import hashlib
            h = hashlib.sha256()
            for uid, meta in db.execute("SELECT id,meta FROM docs ORDER BY id"):
                h.update(meta.encode())
            self.manifest = {"content_hash": h.hexdigest(), "n_documents": db.execute(
                "SELECT count(*) FROM docs").fetchone()[0]}
            self.n = db.execute("SELECT sum(blocks) FROM docs").fetchone()[0]

    def chunk(self, cid):
        m = re.fullmatch(r"([A-Z0-9-]+)(?: p\.\d+)?#([0-9]{1,8})", cid)
        if not m:
            return None
        with connect() as db:
            row = db.execute(SELECT + "WHERE l.id=? AND l.seq=?", m.groups()).fetchone()
        c = passage(row) if row else None
        return c if c and c["chunk_id"] == cid else None

    def retrieve(self, query, filters, k):
        from gridmind_rag.retrieval import Hit
        hits = []
        for rank, c in enumerate(search(query, k, filters=filters), 1):
            m = c["meta"]
            hits.append(Hit(chunk_id=c["chunk_id"], doc_id=c["doc_id"], title=m["title"],
                            text=c["text"], doc_type=m["doc_type"], asset_type="solar",
                            version=m["version"], effective_date="", current=True, superseded_by=None,
                            source_path=m["source_path"], poisoned=False, collection="reference",
                            page=c["page"], rank=rank, bm25_rank=rank,
                            rrf_score=1 / (self.settings.rrf_k + rank)))
        return hits, dict(filters=asdict(filters), n_allowed=self.n, rerank_status="off", backend="solar_fts5")

