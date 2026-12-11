"""IEA PVPS publications via the site's public WordPress REST API (iea-pvps.org/wp-json/wp/v2): key-topic (task)
reports, Trends and Snapshot reports, and National Survey Reports. Each report page carries the PDF in its download
button (``data-file``); the page states "You may download the report without submitting responses", so the optional
newsletter form is never touched. Licence category ``iea-pvps-free-report``.

Tier: Task 13 (performance, operation and reliability) and Task 16 (solar resource and forecasting) reports are
``core``; other task, Trends and Snapshot reports ``supporting``; National Survey Reports ``background``.
"""

from __future__ import annotations

import html
import re
from urllib.parse import urlencode

from . import Collector

API = "https://iea-pvps.org/wp-json/wp/v2/"
TYPES = [
    ("keytopics", "task_report"),
    ("trends_reports", "trends_report"),
    ("snapshot_reports", "snapshot_report"),
    ("national_survey", "national_survey_report"),
]
_FILE = re.compile(r'data-file="(https://iea-pvps\.org/wp-content/uploads/[^"]+\.pdf)"')
_TASK = re.compile(r'report-item__task-name--value">\s*(\d+)')
_NO_FORM = "You may download the report without submitting responses"
TASK_DOMAIN = {
    "13": "solar_pv",
    "16": "solar_resource",
    "14": "grid_integration",
    "17": "grid_integration",
    "12": "solar_pv",
    "15": "solar_pv",
    "1": "solar_pv",
}


class IeaPvps(Collector):
    name = "iea_pvps"

    def batches(self):
        from gridmind_rag.kb import manifest as M

        done = set(self.state.get("pages_done", []))
        for rest, doc_type in TYPES:
            st = self.state.setdefault("types", {}).setdefault(rest, {"page": 0, "done": False})
            while not st["done"]:
                page = st["page"] + 1
                posts = self.fetch_json(
                    API + rest + "?" + urlencode({"per_page": 50, "page": page, "_fields": "id,link,title,date"})
                )
                if posts is None:
                    break  # failed (logged); the next run retries this page
                if not posts:
                    st["done"] = True
                    break
                rows = []
                for p in posts:
                    link = p.get("link")
                    if not link or link in done:
                        continue
                    title = html.unescape(re.sub(r"<[^>]+>", "", (p.get("title") or {}).get("rendered", ""))).strip()
                    base = {
                        "id": M.make_id("iea", link.rstrip("/").rsplit("/", 1)[-1]),
                        "title": title,
                        "landing_url": link,
                    }
                    r = self.client.get(link, expect="html")
                    done.add(link)
                    if not r.ok:
                        self.skip({**base, "source_url": link}, f"report page not fetched ({r.reason})")
                        continue
                    page_html = r.text()
                    files = list(dict.fromkeys(_FILE.findall(page_html)))
                    if not files:
                        self.skip({**base, "source_url": link}, "no PDF download on the report page")
                        continue
                    if _NO_FORM not in page_html and 'class="quform' in page_html:
                        self.skip({**base, "source_url": files[0]}, "download behind a form (not circumvented)")
                        continue
                    task = (_TASK.search(page_html) or [None, None])[1] if rest == "keytopics" else None
                    tier = (
                        ("core" if task in ("13", "16") else "supporting")
                        if rest == "keytopics"
                        else ("background" if rest == "national_survey" else "supporting")
                    )
                    for k, f in enumerate(files[:2]):  # the report, and at most one companion PDF
                        rows.append(
                            {
                                **base,
                                "id": base["id"] + (f"-{k + 1}" if k else ""),
                                "publisher": "IEA PVPS",
                                "source_url": f,
                                "doc_type": doc_type,
                                "domain": TASK_DOMAIN.get(task or "", "solar_pv"),
                                "region": "International",
                                "year": (p.get("date") or "")[:4] or None,
                                "edition": f"Task {task}" if task else None,
                                "licence": "iea-pvps-free-report",
                                "licence_source": f"{link} (free download; page states: '{_NO_FORM}')",
                                "language": None,
                                "tier": tier,
                                "external_id": f"iea-pvps:{p.get('id')}:{k}",
                                "notes": "year = date the page was published on iea-pvps.org",
                            }
                        )
                st["page"] = page
                if len(posts) < 50:
                    st["done"] = True
                self.state["pages_done"] = sorted(done)
                yield rows
