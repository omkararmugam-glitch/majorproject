"""Indian regulator and government documents from their public listing pages. Licence category
``in-government-document`` (public documents of a government regulator).

* CERC (www.cercind.gov.in): draft regulations (the draft text and its explanatory memorandum; one-page public notices
  and hearing schedules are skipped), discussion papers, study reports and annual reports. Title = the row's
  regulation title plus the document label.
* CEA (cea.nic.in): its regulation list is built in the browser from per-file tokens (no static list), so it is not
  collected; MNRE's site (mnre.gov.in) is rendered by JavaScript the same way. Both are logged as not collected.
"""

from __future__ import annotations

import html
import re
from urllib.parse import urljoin

from . import Collector

# CERC's HTTPS endpoint resets the TLS handshake from Python's TLS stack (Windows curl connects); the site serves the
# same public pages over plain HTTP, which is used. Not a block: no page refuses access.
CERC = "http://www.cercind.gov.in/"
PAGES = [
    ("Draft_reg.html", "draft_regulation", "regulation"),
    ("Disc_Paper.html", "discussion_paper", "regulation"),
    ("Study_Rep.html", "study_report", "regulation"),
    ("annual_report.html", "annual_report", "regulation"),
]
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_A = re.compile(r'<a[^>]+href="([^"]+\.pdf)"[^>]*>(.*?)</a>', re.S | re.I)
_SKIP_LABEL = re.compile(r"public notice|hearing|extension|corrigendum|letter|hindi|हिंदी", re.I)
_SITE_PDF = {"orgnigation.pdf", "Act-with-amendment.pdf"}  # site-wide header links on every page


def _text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


class India(Collector):
    name = "india"

    def batches(self):
        from gridmind_rag.kb import manifest as M

        for page, doc_type, domain in PAGES:
            if page in self.state.get("pages_done", []):
                continue
            url = CERC + page
            r = self.client.get(url, expect="html")
            if not r.ok:
                self.skip({"id": None, "title": page, "source_url": url}, f"listing page not fetched ({r.reason})")
                continue
            h = r.path.read_bytes().decode("utf-8", errors="replace")
            rows, seen = [], set()
            for tr in _ROW.findall(h):
                links = _A.findall(tr)
                if not links:
                    continue
                cells = [_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
                title_cell = max(cells, key=len) if cells else ""
                title = re.split(r"\s+\d+\.\s", title_cell)[0][:300] or None
                for href, label in links:
                    if href.rsplit("/", 1)[-1] in _SITE_PDF:
                        continue
                    full = urljoin(url, href.strip())
                    if full in seen:
                        continue
                    seen.add(full)
                    lab = _text(label)
                    item = {
                        "id": M.make_id("cerc", href.rsplit(".", 1)[0]),
                        "source_url": full,
                        "title": f"{title} - {lab}" if title and lab and lab not in title else (title or lab),
                    }
                    if doc_type == "draft_regulation" and (
                        _SKIP_LABEL.search(lab)
                        or not re.search(
                            r"draft|explanatory|memorandum|regulation|amendment|statement of reasons|"
                            r"notification",
                            lab,
                            re.I,
                        )
                    ):
                        self.skip(item, f"not a regulation text ({lab[:60] or 'unlabelled link'})")
                        continue
                    if _SKIP_LABEL.search(lab):
                        self.skip(item, f"not a substantive document ({lab[:60]})")
                        continue
                    year = re.search(r"/(20\d\d|19\d\d)/", "/" + href)
                    rows.append(
                        {
                            **item,
                            "publisher": "Central Electricity Regulatory Commission (CERC)",
                            "landing_url": url,
                            "doc_type": doc_type,
                            "domain": domain,
                            "region": "India",
                            "year": year.group(1) if year else None,
                            "edition": None,
                            "licence": "in-government-document",
                            "licence_source": f"{url} (public document of a statutory regulator, Govt. of India)",
                            "language": None,
                            "tier": "supporting",
                            "external_id": f"cerc:{href}",
                        }
                    )
            self.state.setdefault("pages_done", []).append(page)
            yield rows
        for name, url in (
            ("CEA regulations", "https://cea.nic.in/regulations/notified-regulations?lang=en"),
            ("MNRE documents", "https://mnre.gov.in/en/"),
        ):
            if name not in self.state.get("logged", []):
                self.skip(
                    {"id": None, "title": name, "source_url": url},
                    "not collected: the list is rendered by JavaScript from per-file tokens (no static list)",
                )
                self.state.setdefault("logged", []).append(name)
        yield []
