"""The existing corpus: the 12 real reference PDFs (``data/knowledge_base/sources.csv``, already on disk) and the
synthetic procedure documents (``data/knowledge/``, written for the project: ``synthetic = true``, never counted).

Licences of the 12 were read from the publisher and the PDFs' own text (checked 2026-12-11): DOE-laboratory reports
(NREL, Sandia) are ``us-government-report``; IEA PVPS reports ``iea-pvps-free-report``; the NISE annual report (an
MNRE institute) ``in-government-document``. IRENA's report states its own permissive terms, but IRENA is not in the
brief's list of allowed publishers, and the Fraunhofer ISE report states no licence: both are skipped and listed.
"""

from __future__ import annotations

import csv

from gridmind_rag.config import PROJECT_ROOT

from . import Collector

SOURCES = PROJECT_ROOT / "data" / "knowledge_base" / "sources.csv"
SYNTHETIC = PROJECT_ROOT / "data" / "knowledge"
FAMILY_DOMAIN = {
    "A": "solar_pv",
    "B": "pv_faults",
    "C": "om",
    "D": "pv_forecasting",
    "E": "solar_pv",
    "F": "grid_integration",
    "G": "regulation",
}


def licence_for(publisher: str, filename: str) -> tuple[str | None, str]:
    p, f = publisher.lower(), filename.lower()
    if f.startswith("iea_pvps") or p.startswith("iea pvps"):
        return "iea-pvps-free-report", "iea-pvps.org publication page (free download, no registration required)"
    if f.startswith(("nrel_", "sandia_")) or p.startswith(("nrel", "sandia")):
        return "us-government-report", "DOE national laboratory report (NREL / Sandia report number on the cover)"
    if f.startswith("nise_"):
        return "in-government-document", "National Institute of Solar Energy (MNRE) annual report, nise.res.in"
    if f.startswith("irena_"):
        return (
            "other:irena-terms",
            "the PDF's own notice: 'may be freely used, shared, copied, reproduced, printed "
            "and/or stored, provided that appropriate acknowledgement is given' (IRENA is not an allowed publisher)",
        )
    return None, "no licence statement found in the PDF (first and last pages read)"


class Seed(Collector):
    name = "seed"

    def batches(self):
        from gridmind_rag.kb import manifest as M

        rows = []
        if SOURCES.exists():
            with open(SOURCES, encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    lic, src = licence_for(r["publisher"], r["filename"])
                    fam = (r.get("family") or "")[:1]
                    rows.append(
                        {
                            "id": M.make_id("seed", r["filename"].rsplit(".", 1)[0]),
                            "title": r["title"],
                            "publisher": r["publisher"],
                            "source_url": r["url"],
                            "doc_type": "report",
                            "domain": FAMILY_DOMAIN.get(fam),
                            "region": "India" if fam == "G" else None,
                            "year": r["year"] or None,
                            "edition": None,
                            "licence": lic,
                            "licence_source": src,
                            "language": "en",
                            "tier": "core",
                            "external_id": f"local:{r['filename']}",
                            "notes": f"local file data/knowledge_base/*/{r['filename']}",
                        }
                    )
        yield rows
        syn = []
        for p in sorted(SYNTHETIC.rglob("*.md")):
            rel = p.relative_to(PROJECT_ROOT).as_posix()
            syn.append(
                {
                    "id": M.make_id("synthetic", p.stem),
                    "title": p.stem,
                    "publisher": "GridMind project",
                    "source_url": None,
                    "doc_type": "synthetic_procedure",
                    "domain": p.parent.name,
                    "region": None,
                    "year": None,
                    "edition": None,
                    "licence": None,
                    "licence_source": "written for this project (synthetic)",
                    "language": "en",
                    "tier": None,
                    "synthetic": True,
                    "status": "synthetic",
                    "collector": self.name,
                    "external_id": f"local:{rel}",
                    "notes": rel,
                }
            )
        M.merge(syn)  # bypasses the licence gate: synthetic rows are never ingested
        yield []
