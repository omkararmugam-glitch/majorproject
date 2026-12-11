"""NIST technical series publications (DOI prefix 10.6028) found through the Crossref REST API (api.crossref.org,
an official open API) for grid cybersecurity, smart grid and AI risk/safety topics, published from 2008 (older items
ranked by keyword alone were mostly off-topic). The PDF is NIST's own copy, reached through the DOI (doi.org redirects
to nvlpubs.nist.gov). Licence category ``us-government-work``: NIST publications are works of the US federal
government (17 U.S.C. 105).

FERC and NERC: neither publishes a machine-readable publication list that this task could find (FERC's eLibrary is a
search application; NERC's documents sit on dynamic SharePoint pages), so they are logged as not collected.
"""

from __future__ import annotations

from urllib.parse import urlencode

from . import Collector

API = "https://api.crossref.org/prefixes/10.6028/works"
QUERIES = [
    ("grid_cybersecurity", "smart grid cybersecurity"),
    ("grid_cybersecurity", "energy sector cybersecurity"),
    ("grid_cybersecurity", "industrial control systems security"),
    ("grid_integration", "smart grid interoperability"),
    ("ai_safety", "artificial intelligence risk management"),
    ("ai_safety", "adversarial machine learning"),
    ("ai_safety", "generative artificial intelligence"),
    ("solar_pv", "photovoltaic"),
]


class Nist(Collector):
    name = "nist"
    per_query = 25

    def batches(self):
        from gridmind_rag.kb import manifest as M

        seen = set(self.state.get("seen", []))
        for domain, q in QUERIES:
            if q in self.state.get("queries_done", []):
                continue
            data = self.fetch_json(
                API
                + "?"
                + urlencode(
                    {
                        "query": q,
                        "rows": self.per_query,
                        "filter": "from-pub-date:2008-01-01",
                        "select": "DOI,title,issued,type",
                    }
                )
            )
            if data is None:
                continue  # failed: logged, retried on the next run
            rows = []
            for it in (data.get("message") or {}).get("items", []):
                doi = it.get("DOI", "")
                if not doi or doi in seen:
                    continue
                seen.add(doi)
                suffix = doi.split("/", 1)[-1]  # e.g. NIST.AI.100-1
                pdf = f"https://doi.org/{doi}"  # NIST DOIs resolve to NIST's own PDF
                title = (it.get("title") or [None])[0]
                parts = ((it.get("issued") or {}).get("date-parts") or [[None]])[0]
                rows.append(
                    {
                        "id": M.make_id("nist", suffix),
                        "title": title,
                        "publisher": "National Institute of Standards and Technology (NIST)",
                        "source_url": pdf,
                        "landing_url": f"https://doi.org/{doi}",
                        "doc_type": "technical_publication",
                        "domain": domain,
                        "region": "United States",
                        "year": parts[0] if parts and parts[0] else None,
                        "edition": suffix,
                        "licence": "us-government-work",
                        "licence_source": f"https://doi.org/{doi} (NIST technical series; US federal government "
                        "work, 17 U.S.C. 105)",
                        "language": None,
                        "tier": "supporting",
                        "external_id": f"doi:{doi}",
                    }
                )
            self.state.setdefault("queries_done", []).append(q)
            self.state["seen"] = sorted(seen)
            yield rows
        for name, url in (
            ("FERC publications", "https://www.ferc.gov/"),
            ("NERC publications", "https://www.nerc.com/"),
        ):
            if name not in self.state.get("logged", []):
                self.skip(
                    {"id": None, "title": name, "source_url": url},
                    "not collected: no machine-readable publication list found",
                )
                self.state.setdefault("logged", []).append(name)
        yield []
