"""Which collection(s) a question is searched in. Deterministic rules: no LLM call, so routing is free and testable.

Collections:

* ``procedures``: the synthetic operations knowledge base (SOPs, manuals, compliance guide, standard, glossary).
  Always available.
* ``reference``: real published PV reports. Available only when ``include_reference_corpus`` is on AND its index
  has been built (``build-index --collection reference``).

Rules (first match wins):

1. reference unavailable -> ``procedures``.
2. the question names a publisher or report, or asks what published research, typical values, global or market
   figures say (``REFERENCE_CUES``) and has no operating-procedure cue -> ``reference`` only (both when it also
   names a non-solar asset).
3. both kinds of cue -> ``procedures`` + ``reference``.
4. an operating-procedure cue, or an asset other than solar (and no solar word) -> ``procedures`` only.
5. otherwise a solar/PV question with no cue -> both (the reference reports are solar-only).
6. anything else -> ``procedures``.

Preferences (``preferences``, scaled reference corpus only): an India cue in the question (``INDIA_CUES``) or a
Copilot site located in India prefers ``region = India`` documents; a "latest / newest / current edition" question
prefers the newest edition and reports which one was used; core documents are preferred over supporting and
background ones. They re-rank, never filter, so a question with no India document still gets an answer or abstains as
before.

Results of two collections are never pooled in one evaluation; within one ANSWER the router may combine them, and
every citation says which collection it came from.
"""
from __future__ import annotations

import re

from gridmind_rag.retrieval import infer_assets

PROCEDURES = "procedures"
REFERENCE = "reference"

REFERENCE_CUES = re.compile(
    r"\b(iea|pvps|t13-\d\d|nrel|sandia|sapm|pv_?lib|irena|fraunhofer|ise|nise|mnre|published|literature|"
    r"research|studies|study|report says|according to|industry|global(?:ly)?|worldwide|market|"
    r"typical(?:ly)?|on average|average annual|median|degradation rate|rate of degradation|%/a|%/year|per year|"
    r"lcoe|levell?[iy]s?ed cost|cost of electricity|installation cost|installed cost|capex|module price|"
    r"efficiency record|record efficiency|cell efficiency|module efficiency|market share|topcon|heterojunction|hjt|"
    r"perc|perovskite|tandem|bifacial|letid|light-induced|potential-induced|pid|uv-induced|snail trail|"
    r"temperature coefficient|noct|irradiance|ghi|dni|dhi|pyranometer|pyrheliometer|clear-sky|clearness|"
    r"performance ratio|performance loss rate|plr|soiling (?:loss|rate|ratio)|soiling losses|availability loss|"
    r"loss factors?|performance model(?:l?ing)?|uncertainty|india(?:n)?|delhi|outdoor testing|cerc|"
    r"grid code|deviation settlement)\b", re.I)
INDIA_CUES = re.compile(r"\b(india(?:n)?|cerc|cea|mnre|nise|seci|rldc|sldc|nldc|grid-india|posoco|iegc|"
                        r"deviation settlement|dsm regulations?|state (?:electricity )?regulatory commission|"
                        r"kerc|merc|rerc|tnerc|derc|rajasthan|gujarat|karnataka|tamil nadu|maharashtra|delhi|"
                        r"jaipur)\b", re.I)
LATEST_CUES = re.compile(r"\b(latest|newest|most recent|current (?:edition|version|revision)|up[- ]to[- ]date|"
                         r"recent edition)\b", re.I)
# India's bounding box (approximate): a Copilot site inside it prefers Indian documents
INDIA_BOX = (6.0, 37.5, 68.0, 97.5)
PROCEDURE_CUES = re.compile(
    r"\b(sop|procedure|our procedure|site procedure|permit|lockout|lock-out|tagout|isolat\w*|switching|"
    r"authorised person|control engineer|shift|escalat\w*|incident|severity|alarm|trip|interval|work order|cmms|"
    r"step \d+|steps|approve|approval|manual says|our manual|glossary|compliance guide|gqs|gerc|hx-250|cv-500|"
    r"ventaro|solvaran|cellvane|tarnwick|e-\d{3}|w-\d{3}|b-\d{2}|s-\d{2})\b", re.I)


# PV technology words: a question using one is about solar even if it also says "cell" (a BESS keyword)
SOLAR_TECH = re.compile(
    r"\b(pv|photovoltaic|solar|perovskite|topcon|heterojunction|hjt|perc|tandem|bifacial|letid|pid|uvid|"
    r"wafer|c-si|cdte|cigs|irradiance|pyranometer|soiling|module temperature)\b", re.I)


def site_region(lat, lon) -> str | None:
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    return "India" if INDIA_BOX[0] <= la <= INDIA_BOX[1] and INDIA_BOX[2] <= lo <= INDIA_BOX[3] else None


def preferences(question: str, region: str | None = None) -> dict:
    """Soft retrieval preferences for the reference collection: {"region", "latest", "tier", "why"}."""
    q = question or ""
    why = []
    reg = None
    if INDIA_CUES.search(q):
        reg, _ = "India", why.append("India cue in the question")
    elif region:
        reg, _ = region, why.append(f"the site is in {region}")
    latest = bool(LATEST_CUES.search(q))
    if latest:
        why.append("asks for the latest edition")
    return {"region": reg, "latest": latest, "tier": True, "why": why}


def available(settings, reference_ready: bool) -> list[str]:
    return [PROCEDURES, REFERENCE] if (settings.include_reference_corpus and reference_ready) else [PROCEDURES]


def route(question: str, avail: list[str], asset_context: str | None = None) -> dict:
    """{"collections": [...], "reason": str, "reference_cue": bool}."""
    ref_cue = bool(REFERENCE_CUES.search(question or ""))
    if re.search(r"\bworld\b", question or "", re.I) and SOLAR_TECH.search(question or ""):
        ref_cue = True
    if REFERENCE not in avail:
        return {"collections": [PROCEDURES], "reason": "reference collection off or not built",
                "reference_cue": ref_cue}
    proc_cue = bool(PROCEDURE_CUES.search(question or ""))
    assets = [asset_context] if asset_context else infer_assets(question or "")
    # "cell", "module temperature" etc. also match other assets' keywords: a solar word settles it
    solar = "solar" in assets or bool(SOLAR_TECH.search(question or ""))
    non_solar = [] if solar else [a for a in assets if a != "general"]
    if ref_cue and not proc_cue:
        if non_solar:
            return {"collections": [PROCEDURES, REFERENCE], "reason": "reference cue with a non-solar asset word",
                    "reference_cue": True}
        return {"collections": [REFERENCE], "reason": "asks about published research or reference figures",
                "reference_cue": True}
    if ref_cue and proc_cue:
        return {"collections": [PROCEDURES, REFERENCE], "reason": "both a procedure cue and a reference cue",
                "reference_cue": True}
    if proc_cue or non_solar:
        return {"collections": [PROCEDURES], "reason": "operating procedure or non-solar asset",
                "reference_cue": ref_cue}
    if assets == ["solar"]:
        return {"collections": [PROCEDURES, REFERENCE], "reason": "solar question without a cue: both collections",
                "reference_cue": False}
    return {"collections": [PROCEDURES], "reason": "default", "reference_cue": False}
