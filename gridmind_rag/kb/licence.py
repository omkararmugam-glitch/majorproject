"""Which documents may be stored and indexed, and why.

Two kinds of permission, both recorded per document with where they were read (``licence_source``):

* an explicit open licence on the item (open-access papers): only CC BY, CC BY-SA and CC0 (any version) or a public
  domain mark. NC and ND variants, "other-oa", publisher-specific and missing licences are refused.
* a publisher whose public documents the corpus brief allows (US government and DOE-laboratory reports via OSTI,
  NIST, FERC, NERC; Indian government and regulator documents; IEA PVPS free reports). The licence field then names
  that category, e.g. ``us-government-report``, never an invented licence.

Paywalled standards (IEC, IEEE, NFPA, ISO, ASTM, UL standards) are refused even if a copy is found.
"""

from __future__ import annotations

import re

OPEN = {"cc-by", "cc-by-sa", "cc0", "public-domain"}
CATEGORIES = {
    "us-government-report": "US government / DOE national laboratory report released for public access",
    "us-government-work": "work of the US federal government (17 U.S.C. 105)",
    "in-government-document": "public document of an Indian government ministry or regulator",
    "iea-pvps-free-report": "IEA PVPS report published free of charge on iea-pvps.org",
    "nerc-public-document": "NERC public document posted on nerc.com (no explicit licence; allowed by the brief)",
}
_STANDARD = re.compile(r"\b(IEC|IEEE\s+Std|NFPA|ISO(?:/IEC)?|ASTM|UL)\s*[- ]?\d{2,5}\b|\bIEEE\s+Standard\b", re.I)
_STD_PUBLISHER = re.compile(
    r"\b(International Electrotechnical Commission|IEEE Standards|National Fire Protection|"
    r"International Organization for Standardization|ASTM International|UL Standards)\b",
    re.I,
)


def normalise(raw: str | None) -> str | None:
    """A licence string or URL -> cc-by | cc-by-sa | cc0 | public-domain | cc-by-nc... | other:<raw> | None."""
    if not raw:
        return None
    s = str(raw).strip().lower()
    if s in ("cc-by", "cc-by-sa", "cc0", "public-domain"):
        return s
    s = s.replace("_", "-").replace(" ", "-")
    if "publicdomain/zero" in s or s in ("cc0-1.0", "cc-zero") or s.startswith("cc0"):
        return "cc0"
    if "publicdomain/mark" in s or s in ("public-domain", "pd", "publicdomain"):
        return "public-domain"
    m = re.search(r"(?:licenses/|cc-)((?:by)(?:-(?:nc|sa|nd))*)", s)
    if m:
        return "cc-" + m.group(1)
    return "other:" + str(raw).strip()[:80]


def is_open(lic: str | None) -> bool:
    return lic in OPEN


def standard_reason(title: str | None, publisher: str | None) -> str | None:
    """A paywalled standard is never ingested: the reason, or None."""
    if title and _STANDARD.search(title) and re.search(r"\bstandard|\bstd\b|^\s*(IEC|ISO|NFPA|ASTM|UL)\b", title, re.I):
        return "paywalled_standard (title names an IEC/IEEE/NFPA/ISO/ASTM/UL standard)"
    if publisher and _STD_PUBLISHER.search(publisher):
        return "paywalled_standard (standards body publisher)"
    return None


def decide(licence: str | None, title: str | None = None, publisher: str | None = None) -> tuple[bool, str]:
    """(may ingest, reason). ``licence`` is a normalised open licence or a category from CATEGORIES."""
    std = standard_reason(title, publisher)
    if std:
        return False, std
    if licence is None:
        return False, "licence_unknown"
    if licence in OPEN or licence in CATEGORIES:
        return True, "ok"
    if licence.startswith("cc-by-") and ("nc" in licence or "nd" in licence):
        return False, f"licence_not_open ({licence}: non-commercial or no-derivatives)"
    return False, f"licence_not_open ({licence})"
