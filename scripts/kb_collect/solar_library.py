"""Build an independent full-text solar reference supplement from local articles and reports."""
import csv
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from xml.etree import ElementTree as ET

from gridmind_rag.kb import cache_dir, manifest, quality, licence, KB_DIR
from gridmind_rag.kb.build import file_for, load_pages
from scripts.kb_collect.solar_pmc import ROOT, license_url

SOLAR = re.compile(r"\b(?:photovoltaic\w*|pv|pvps|solar (?:panels?|cells?|modules?|energy|power|irradiance|radiation|resource|forecast\w*|generation|array|plants?|installations?|inverters?|farms?|systems?))\b", re.I)
TOPICS = [
    ("Panel safety", r"\bfire\b|firefighter|safety of (?:pv|bipv|solar)|electrical safety|quality and safety|electric shock|electrocution|arc.fault|ground.fault|hot.?spot|flammab|ignition"),
    ("Forecasting", r"forecast|predict(?:ing|ion|ive)|day.ahead|nowcast"),
    ("Faults and reliability", r"fault|defect|failure|degrad|anomal|reliab|damage|crack|thermograph"),
    ("Maintenance and losses", r"soiling|cleaning|maintenance|shading|power loss|dust|inspection"),
    ("Irradiance and weather", r"irradiance|solar radiation|cloud cover|solar resource|weather"),
    ("Systems and grid", r"grid|inverter|storage|microgrid|battery|hybrid"),
    ("Cells and materials", r"cell|perovskite|material|silicon|polymer|film|absorber"),
]


def in_scope(title):
    if re.search(r"retin(?:a|al)|prosthe|optogenetic|neural stimulation|synaptic|implantable|scintillator|"
                 r"biomedical|visual acuity|photoreceptor|bacterial community|soil microbial|prosthetic|"
                 r"photovoltaic effect in|biointerface|cardiac|cancer|phototherapy|photovoltaic neuron|"
                 r"polycythemia|retraction|corrigendum|correction to", title, re.I):
        return False
    return bool(re.search(r"photovoltaic|\bpv\b|\bsolar |bipv|pvps|irradiance|solar-cell", title, re.I))


def topic(title):
    return next((key for key, pat in TOPICS if re.search(pat, title, re.I)), "PV technology")


def text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def articles():
    for path in sorted(ROOT.glob("PMC*.xml.gz")):
        with gzip.open(path) as fh:
            raw = fh.read()
        root = ET.fromstring(raw)
        a = root.find("front/article-meta")
        url = license_url(root)
        title = text(a.find("title-group/article-title"))
        uid = path.name.split(".")[0]
        if (not licence.is_open(licence.normalise(url)) or not SOLAR.search(title)
                or root.get("article-type") not in ("research-article", "review-article")
                or re.search(r"\bretract(?:ed|ion)\b|^correction", title, re.I)):
            continue
        if not any(text(el).removeprefix("PMC") == uid[3:] for el in a.findall("article-id")):
            continue
        body = [text(p) for p in root.findall("body//p")]
        yield dict(id=uid, title=title, publisher=text(root.find("front/journal-meta/publisher/publisher-name")),
                   year=a.findtext("pub-date/year") or "", source_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{uid}/",
                   licence=licence.normalise(url), licence_source=url, sha256=hashlib.sha256(raw).hexdigest(),
                   doc_type="research_article", doi=text(a.find("article-id[@pub-id-type='doi']"))), [
                       (None, "\n".join(body))]


def reports():
    for r in manifest.read():
        if (r["status"] not in ("downloaded", "accepted") or r["collector"] == "seed"
                or r["synthetic"].lower() == "true" or not r["source_url"]
                or not licence.decide(r["licence"], r["title"], r["publisher"])[0]):
            continue
        if r["collector"] != "iea_pvps" and not SOLAR.search(r["title"]):
            continue
        path = file_for(r)
        if not path.is_file():
            continue
        pages = load_pages(r["sha256"])
        if not pages:
            import pymupdf
            try:
                with pymupdf.open(path) as pdf:
                    pages = [p.get_text(sort=True) for p in pdf]
            except (RuntimeError, ValueError, pymupdf.FileDataError):
                continue
        if not pages or not SOLAR.search(r["title"] + " " + " ".join(pages[:5])):
            continue
        from gridmind_rag.kb.files import sha256_file
        if sha256_file(path) != r["sha256"]:
            continue
        meta = {key: r[key] for key in ("title", "publisher", "year", "source_url", "licence", "licence_source",
                                         "sha256", "doc_type")}
        yield dict(meta, id=r["id"].upper(), doi=""), list(enumerate(pages, 1))


def chunks(pages):
    for page, body in pages:
        tokens = body.split()
        for pos in range(0, len(tokens), 180):
            words = tokens[pos:pos + 205]
            if len(words) >= 35:
                yield page, " ".join(words)


def build():
    root = cache_dir()
    target = root / "solar_library.sqlite"
    import tempfile
    with tempfile.NamedTemporaryFile(dir=root, suffix=".building", delete=False) as f:
        from pathlib import Path
        tmp = Path(f.name)
    db = sqlite3.connect(tmp)
    db.executescript("""
    CREATE TABLE docs (id TEXT PRIMARY KEY, meta TEXT, topic TEXT, blocks INTEGER);
    CREATE VIRTUAL TABLE passages USING fts5(title, body, tokenize='porter unicode61');
    CREATE TABLE locations (rowid INTEGER PRIMARY KEY, id TEXT, page INTEGER, seq INTEGER, UNIQUE(id,seq));
    """)
    seen, sigs, catalog = set(), {}, []
    from itertools import chain
    for meta, pages in chain(articles(), reports()):
        uid = meta["id"]
        if not in_scope(meta["title"]):
            continue
        raw = " ".join(t for _, t in pages)
        if len(SOLAR.findall(raw)) < 5:
            continue
        ws = quality.words(raw)
        if quality.check(ws):
            continue
        keys = {re.sub(r"\W", "", meta["title"].lower()), meta["sha256"], quality.text_hash(ws)}
        if meta["doi"]:
            keys.add(meta["doi"].lower())
        if seen.intersection(keys):
            continue
        sig = quality.minhash(ws)
        if any(quality.jaccard(sig, s) >= quality.NEAR_DUP_THRESHOLD for s in sigs.values()):
            continue
        parts = list(chunks(pages))
        if not parts:
            continue
        sigs[uid] = sig
        seen.update(keys)
        meta.update(topic=topic(meta["title"]), blocks=len(parts))
        db.execute("INSERT INTO docs VALUES(?,?,?,?)", (uid, json.dumps(meta), meta["topic"], len(parts)))
        for i, (page, content) in enumerate(parts, 1):
            row = db.execute("INSERT INTO passages VALUES(?,?)", (meta["title"], content)).lastrowid
            db.execute("INSERT INTO locations VALUES(?,?,?,?)", (row, uid, page, i))
        catalog.append(meta)
        if len(catalog) % 100 == 0:
            db.commit()
            print(len(catalog), uid, flush=True)
    db.commit()
    print(len(catalog), Counter(row['topic'] for row in catalog), flush=True)
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    db.close()
    if len(catalog) < 1000:
        print("Below goal, retained staging file only")
        return
    tmp.replace(target)
    with (KB_DIR / "solar_library.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)


if __name__ == "__main__":
    build()

