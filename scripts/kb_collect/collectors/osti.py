"""OSTI.gov public API (https://www.osti.gov/api/v1/records): DOE and national-laboratory technical reports with a
full text on OSTI (NREL/NLR, Sandia, PNNL, ORNL, LBNL, ANL, INL, LLNL...). Only ``Technical Report`` records with a
``fulltext`` link, published in the United States, are proposed; licence category ``us-government-report``.

``domain`` is the topic of the query that found the record (not a judgement of its content); the first query to find
a record keeps it.
"""

from __future__ import annotations

from urllib.parse import urlencode

from . import Collector

API = "https://www.osti.gov/api/v1/records"
ROWS = 100
QUERIES = [
    ("solar_pv", "photovoltaic system performance"),
    ("solar_pv", "photovoltaic module degradation reliability"),
    ("solar_pv", "photovoltaic soiling"),
    ("solar_pv", "PV inverter reliability"),
    ("om", "photovoltaic operations and maintenance"),
    ("solar_resource", "solar resource irradiance measurement"),
    ("pv_forecasting", "solar power forecasting"),
    ("pv_forecasting", "solar irradiance forecasting"),
    ("pv_faults", "photovoltaic fault detection"),
    ("pv_faults", "photovoltaic arc fault ground fault"),
    ("grid_integration", "distribution grid photovoltaic hosting capacity"),
    ("grid_integration", "inverter-based resources grid integration"),
    ("grid_integration", "grid-forming inverter"),
    ("grid_integration", "renewable integration power system operations"),
    ("bess", "battery energy storage system grid"),
    ("bess", "lithium-ion battery safety thermal runaway"),
    ("wind", "wind power forecasting"),
    ("wind", "wind turbine reliability operations"),
    ("grid_cybersecurity", "cybersecurity distributed energy resources"),
    ("grid_cybersecurity", "power grid cybersecurity"),
    ("ai_safety", "machine learning security adversarial"),
]


class Osti(Collector):
    name = "osti"
    per_query = 70

    def batches(self):
        seen = set(self.state.get("seen_ids", []))
        for domain, q in QUERIES:
            st = self.state.setdefault("queries", {}).setdefault(q, {"page": 0, "taken": 0, "done": False})
            while not st["done"] and st["taken"] < self.per_query:
                page = st["page"] + 1
                url = (
                    API
                    + "?"
                    + urlencode(
                        {"q": q, "product_type": "Technical Report", "has_fulltext": "true", "rows": ROWS, "page": page}
                    )
                )
                data = self.fetch_json(url)
                if not data:
                    break  # failed (logged); the next run retries this page
                rows = []
                for rec in data:
                    oid = str(rec.get("osti_id") or "")
                    if not oid or oid in seen:
                        continue
                    seen.add(oid)
                    row = self.row(rec, domain)
                    if row is None:
                        continue
                    if not row["source_url"]:
                        self.skip(row, "no_fulltext_link")
                        continue
                    if (rec.get("language") or "").lower() not in ("english", "en", ""):
                        self.skip(row, f"language ({rec.get('language')})")
                        continue
                    if rec.get("country_publication") and rec["country_publication"] != "United States":
                        self.skip(row, f"not a US publication ({rec['country_publication']})")
                        continue
                    rows.append(row)
                    st["taken"] += 1
                    if st["taken"] >= self.per_query:
                        break
                st["page"] = page
                if len(data) < ROWS:
                    st["done"] = True
                self.state["seen_ids"] = sorted(seen)
                yield rows

    @staticmethod
    def row(rec: dict, domain: str) -> dict | None:
        from gridmind_rag.kb import manifest as M

        oid = str(rec["osti_id"])
        links = {lk.get("rel"): lk.get("href") for lk in rec.get("links") or []}
        orgs = rec.get("research_orgs") or []
        pub = orgs[0].split(",")[0].strip() if orgs else None
        date = rec.get("publication_date") or ""
        return {
            "id": M.make_id("osti", oid),
            "title": rec.get("title"),
            "publisher": pub,
            "source_url": links.get("fulltext"),
            "landing_url": links.get("citation"),
            "doc_type": "technical_report",
            "domain": domain,
            "region": "United States",
            "year": date[:4] if date[:4].isdigit() else None,
            "edition": rec.get("report_number"),
            "licence": "us-government-report",
            "licence_source": f"{links.get('citation') or 'https://www.osti.gov/biblio/' + oid} "
            "(OSTI record, product type Technical Report, full text released by DOE)",
            "language": "en" if (rec.get("language") or "").lower() in ("english", "en") else None,
            "tier": "supporting",
            "external_id": f"osti:{oid}",
        }
