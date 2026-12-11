"""Open-access papers via the OpenAlex API (https://api.openalex.org/works), filtered to an explicit open licence on
the best open-access location: CC BY, CC BY-SA or CC0 (``best_oa_location.license``). Only items with a PDF URL are
proposed; most are arXiv preprints (downloaded from arxiv.org/pdf, which allows it with a 15 s crawl delay).

The licence is OpenAlex's reading of the location (for arXiv: the licence the authors chose on submission). It is
recorded with the OpenAlex work id and the landing page so it can be checked.
"""

from __future__ import annotations

from urllib.parse import urlencode

from gridmind_rag.kb.licence import normalise

from . import Collector

API = "https://api.openalex.org/works"
QUERIES = [
    ("pv_forecasting", "solar photovoltaic power forecasting"),
    ("pv_forecasting", "solar irradiance forecasting deep learning"),
    ("pv_faults", "photovoltaic fault detection"),
    ("pv_faults", "photovoltaic anomaly detection"),
    ("grid_integration", "grid integration of renewable energy"),
    ("grid_integration", "inverter-based resources power system stability"),
    ("bess", "battery energy storage system grid"),
    ("bess", "lithium-ion battery state of health estimation"),
    ("wind", "wind power forecasting"),
    ("grid_cybersecurity", "smart grid cybersecurity"),
    ("grid_cybersecurity", "false data injection attack power system"),
    ("ai_safety", "large language model security prompt injection"),
    ("ai_safety", "AI safety alignment large language models"),
    ("ai_safety", "jailbreak attacks large language models"),
]
FILTER = "best_oa_location.license:cc-by|cc-by-sa|cc0,language:en,type:article|preprint,best_oa_location.is_oa:true"
SELECT = "id,doi,title,publication_year,language,type,best_oa_location,primary_location"


class OpenAlex(Collector):
    name = "openalex"
    per_query = 60

    def batches(self):
        seen = set(self.state.get("seen_ids", []))
        for domain, q in QUERIES:
            st = self.state.setdefault("queries", {}).setdefault(q, {"cursor": "*", "taken": 0, "done": False})
            while not st["done"] and st["taken"] < self.per_query:
                url = (
                    API
                    + "?"
                    + urlencode(
                        {"search": q, "filter": FILTER, "per_page": 100, "cursor": st["cursor"], "select": SELECT}
                    )
                )
                data = self.fetch_json(url)
                if not data or "results" not in data:
                    break  # failed (logged, e.g. rate limited); the next run retries
                rows = []
                for w in data["results"]:
                    wid = (w.get("id") or "").rsplit("/", 1)[-1]
                    if not wid or wid in seen:
                        continue
                    seen.add(wid)
                    row = self.row(w, domain)
                    if not row["source_url"]:
                        self.skip(row, "no_pdf_url on the open-access location")
                        continue
                    rows.append(row)
                    st["taken"] += 1
                    if st["taken"] >= self.per_query:
                        break
                nxt = (data.get("meta") or {}).get("next_cursor")
                st["cursor"] = nxt or st["cursor"]
                if not nxt or not data["results"]:
                    st["done"] = True
                self.state["seen_ids"] = sorted(seen)
                yield rows

    @staticmethod
    def row(w: dict, domain: str) -> dict:
        from gridmind_rag.kb import manifest as M

        wid = (w.get("id") or "").rsplit("/", 1)[-1]
        loc = w.get("best_oa_location") or {}
        src = loc.get("source") or {}
        pdf = loc.get("pdf_url")
        if pdf and "arxiv.org/abs/" in pdf:
            pdf = pdf.replace("/abs/", "/pdf/")
        lic = normalise(loc.get("license"))
        is_arxiv = "arxiv" in (src.get("display_name") or "").lower() or "arxiv.org" in (pdf or "")
        return {
            "id": M.make_id("oa", wid),
            "title": w.get("title"),
            "publisher": src.get("display_name"),
            "source_url": pdf,
            "landing_url": loc.get("landing_page_url"),
            "doc_type": "preprint" if is_arxiv or w.get("type") == "preprint" else "journal_article",
            "domain": domain,
            "region": None,
            "year": w.get("publication_year"),
            "edition": loc.get("version"),
            "licence": lic,
            "licence_source": f"OpenAlex {w.get('id')} best_oa_location.license={loc.get('license')} "
            f"(landing page {loc.get('landing_page_url')})",
            "language": w.get("language"),
            "tier": "background",
            "external_id": f"openalex:{wid}",
        }
