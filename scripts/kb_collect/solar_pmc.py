"""Fetch openly licensed solar research from the public PMC Open Data distribution."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
import re
import threading
import time
import json
import gzip
import requests
from gridmind_rag.kb import cache_dir
from gridmind_rag.kb.licence import normalise, is_open

ROOT = cache_dir() / "solar_pmc"
QUERIES = {
    "safety": '(photovoltaic[Title] OR "solar panel"[Title] OR "solar panels"[Title]) AND (fire[Title/Abstract] OR fault[Title/Abstract] OR safety[Title/Abstract] OR hazard[Title/Abstract] OR hotspot[Title/Abstract] OR defect[Title/Abstract])',
    "forecast": '(solar[Title] OR photovoltaic[Title]) AND (forecast*[Title] OR predict*[Title] OR irradiance[Title])',
    "systems": 'photovoltaic[Title] OR "solar power"[Title] OR "solar panels"[Title] OR "solar panel"[Title]',
}
LOCAL = threading.local()


def ids():
    seen = set()
    for key, query in QUERIES.items():
        dest = ROOT / (key + ".json")
        if not dest.exists():
            time.sleep(.5)
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                             params=dict(db="pmc", term="(" + query + ") AND open access[filter]",
                                         retmax=7000, retmode="json"), timeout=45)
            r.raise_for_status()
            found = r.json()["esearchresult"]["idlist"]
            if not found:
                raise RuntimeError("No IDs for " + key)
            dest.write_text(json.dumps(found))
        found = json.loads(dest.read_text())
        print(key, len(found), flush=True)
        for uid in found:
            if uid.isdigit() and uid not in seen:
                seen.add(uid)
                yield "PMC" + uid


def license_url(root):
    for lic in root.findall("./front/article-meta/permissions/license"):
        for url in [lic.get("{http://www.w3.org/1999/xlink}href"), lic.findtext("{*}license_ref")]:
            if url and re.fullmatch(r"https?://creativecommons\.org/(?:licenses/by(?:-sa)?|publicdomain/zero)/[0-9.]+/?", url.strip()):
                return url.strip()
    return ""


def fetch(pmc):
    dest = ROOT / (pmc + ".xml.gz")
    if dest.exists():
        return "saved"
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    name = pmc + ".1"
    url = f"https://pmc-oa-opendata.s3.amazonaws.com/{name}/{name}.xml"
    try:
        with LOCAL.session.get(url, timeout=(10, 25), stream=True) as r:
            if not r.ok:
                return str(r.status_code)
            data = bytearray()
            for part in r.iter_content(65536):
                data.extend(part)
                if len(data) > 12000000:
                    return "size"
        root = ET.fromstring(data)
        if root.tag != 'article' or root.find('body') is None:
            return "type"
        if not is_open(normalise(license_url(root))):
            return "licence"
        tmp = dest.with_suffix(".part")
        with gzip.open(tmp, "wb", compresslevel=3) as f:
            f.write(data)
        tmp.replace(dest)
        return "saved"
    except (requests.RequestException, ET.ParseError) as ex:
        return type(ex).__name__


if __name__ == "__main__":
    import sys
    from collections import Counter
    ROOT.mkdir(parents=True, exist_ok=True)
    target = int(sys.argv[1])
    counts = Counter()
    pool = ids()
    from itertools import islice
    with ThreadPoolExecutor(10) as ex:
        while counts["saved"] < target:
            group = list(islice(pool, 40))
            if not group:
                break
            counts.update(ex.map(fetch, group))
            print(dict(counts), flush=True)
            if counts["429"] or counts["503"] > 4 or sum(counts.values()) >= 120 and not counts["saved"]:
                break

