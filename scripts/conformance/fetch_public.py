"""Download the public real PV datasets the conformance suite runs on (an UNTRACKED step: the data never enters git).

Source: NREL PVDAQ public datasets on the Open Energy Data Initiative (OEDI) data lake,
https://data.openei.org/submissions/4568 ("Photovoltaic Data Acquisition (PVDAQ) Public Datasets").
Licence: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/), as stated on that page.
Each system publishes one CSV per day at
    https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/pvdata/system_id=<id>/year=<y>/month=<m>/day=<d>/system_<id>__date_<y>_<mm>_<dd>.csv

The daily files of one span are concatenated AS PUBLISHED (no value is changed, no column renamed) into
    data/external/pvdaq/system_<id>.csv
and the manifest (``data/external/pvdaq/manifest.json``, copied to the tracked ``artifacts/conformance/sources.json``)
records, per system: the span, every day requested, which were missing, the rows, the SHA-256 of the combined file,
the licence and the attribution. A missing day is recorded, never filled.

    python scripts/conformance/fetch_public.py            # all systems in SYSTEMS (idempotent: a present file is kept)
    python scripts/conformance/fetch_public.py --force    # download again

``split`` says which systems are DEVELOPMENT and which are HELD OUT: held-out files are never opened while the code is
being developed; the suite reports them separately (scripts/conformance/run_suite.py).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "pvdaq"
TRACKED = ROOT / "artifacts" / "conformance" / "sources.json"
BASE = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/pvdata"
LANDING = "https://data.openei.org/submissions/4568"
LICENCE = {"name": "Creative Commons Attribution 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
           "stated_at": LANDING}
ATTRIBUTION = ("NREL PVDAQ public datasets, Open Energy Data Initiative (OEDI), U.S. Department of Energy / National "
               "Renewable Energy Laboratory")

# system id -> (span start, span end inclusive, split, what the public metadata says: name and location)
# Location and name are copied from pvdaq/csv/systems.csv; everything else is learned by the pipeline from the file.
SYSTEMS = {
    1429: ("2017-04-01", "2017-05-31", "dev", "RTC-SNL-Baseline, Albuquerque NM"),
    1422: ("2015-05-01", "2015-06-30", "dev", "RTC-VT-Baseline, Vermont"),
    1403: ("2015-04-01", "2015-05-31", "dev", "RTC-FSEC-Baseline, Cocoa FL"),
    1199: ("2012-04-01", "2012-06-30", "dev", "Distributed Sun - Hunt Valley MD"),
    2:    ("2012-05-01", "2012-06-30", "dev", "Residential 1a, Golden CO"),
    1230: ("2004-04-01", "2004-06-30", "dev", "FSEC - Zero Energy House - Livermore CA"),
    1207: ("2011-05-01", "2011-06-30", "dev", "Campbell Scientific HQ 2-axis tracker, Logan UT"),
    # the EARLIER held-out set (1423, 1239, 4) and the FIRST "fresh" held-out set (4902 ... 1431, code freeze 8417c35):
    # all DEVELOPMENT files now. Their results were seen and fixes (a)-(e) were made because of them (RECLASSIFIED);
    # their first-contact results are kept, never deleted (artifacts/conformance/first_contact_before_fixes.json)
    1423: ("2016-04-01", "2016-05-31", "dev", "RTC-NV-Baseline, Las Vegas NV"),
    1239: ("2013-05-01", "2013-07-31", "dev", "Univ. of Maine - Presque Isle ME"),
    4:    ("2012-05-01", "2012-07-31", "dev", "NREL x-Si -1, Golden CO"),
    4902: ("2016-06-01", "2016-07-31", "dev", "NIST_Ground_1, Gaithersburg MD"),
    1418: ("2017-09-01", "2017-10-31", "dev", "Clark County-NV - Desert Breeze, Las Vegas NV"),
    1416: ("2016-03-01", "2016-04-30", "dev", "GSA Sanford Federal Building, Austin TX"),
    1229: ("2002-01-01", "2002-02-28", "dev", "FSEC - Zero Energy House - Lakeland FL"),
    1256: ("2013-03-01", "2013-04-30", "dev", "Residential - NOLA -13 - District A South, New Orleans LA"),
    1219: ("2013-10-01", "2013-11-30", "dev", "Mercury Solar Systems - Array 10, NY"),
    1431: ("2012-07-01", "2012-08-31", "dev", "NREL Windsite PV 1-axis, CO"),
}
# the NEW held-out set: chosen and keyed from published metadata only (scripts/conformance/heldout_keys.py --select),
# its keys committed before the code freeze; each span is two consecutive published months
SELECTION = ROOT / "artifacts" / "conformance" / "keys" / "held_out_selection.json"


def _held_out_selection() -> dict:
    import calendar
    if not SELECTION.exists():
        return {}
    out = {}
    for c in json.loads(SELECTION.read_text(encoding="utf-8"))["selected"]:
        y, m = (int(x) for x in c["span"][1].split("-")[:2])
        out[int(c["system"])] = (c["span"][0], f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}", "held_out",
                                 c["label"])
    return out


SYSTEMS.update({k: v for k, v in _held_out_selection().items() if k not in SYSTEMS})

# every split change, appended to the manifest record's split_history (never rewritten, never deleted)
_FIRST = ("first contact at the code freeze 8417c35 (run d7213ec, 2026-12-09); fixes (a)-(e) (commits 9a2247b, "
          "bfaa56b, 38aa9cd, ef8bba0, 4b3e232) were made because of what it showed, so the system can no longer be "
          "held out: a DEVELOPMENT file from then on; its first-contact result is kept in "
          "artifacts/conformance/first_contact_before_fixes.json")
RECLASSIFIED = {
    **{sid: [{"split": "held_out", "until": "2026-12-09", "why": _FIRST}] for sid in
       (4902, 1418, 1416, 1229, 1256, 1219, 1431)},
    1423: [{"split": "held_out_seen", "until": "2026-12-09", "why": "its first-contact result (run d7213ec, held out "
            "but already seen) is kept with the fresh set's; fixes (a)-(e) were made after it: a DEVELOPMENT file"}],
    4: [{"split": "held_out_seen", "until": "2026-12-09", "why": "its first-contact result (run d7213ec, held out but "
         "already seen) is kept with the fresh set's; fixes (a)-(e) were made after it: a DEVELOPMENT file"}],
}


def record_history(manifest: dict) -> None:
    for sid, entries in RECLASSIFIED.items():
        rec = manifest.get(str(sid))
        if rec is None:
            continue
        hist = rec.setdefault("split_history", [])
        for e in entries:
            if not any(h.get("split") == e["split"] and h.get("why") == e["why"] for h in hist):
                hist.append(e)


METADATA_URL = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/systems.csv"
# a second span of a DEVELOPMENT system, for the multi-year case (written as system_<id>_<year>.csv)
EXTRA_SPANS = {2: [("2013-05-01", "2013-06-30")]}


def day_url(sid: int, d: date) -> str:
    return (f"{BASE}/system_id={sid}/year={d.year}/month={d.month}/day={d.day}/"
            f"system_{sid}__date_{d.year}_{d.month:02d}_{d.day:02d}.csv")


def _get(url: str, tries: int = 3) -> bytes | None:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "solar-prediction-conformance/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):            # S3 answers 403/404 for a day that was never published
                return None
            time.sleep(1 + 2 * k)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"could not download {url} after {tries} tries")


def fetch_system(sid: int, start: str, end: str) -> dict:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    days = [d0 + timedelta(n) for n in range((d1 - d0).days + 1)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        blobs = list(ex.map(lambda d: _get(day_url(sid, d)), days))
    header, body, missing = None, [], []
    for d, b in zip(days, blobs):
        if b is None or not b.strip():
            missing.append(d.isoformat())
            continue
        lines = b.decode("utf-8", errors="replace").splitlines()
        if header is None:
            header = lines[0]
        elif lines[0] != header:
            # a day whose columns differ is kept out and recorded: concatenating it would misalign every value
            missing.append(f"{d.isoformat()} (columns differ from the first day)")
            continue
        body.extend(ln for ln in lines[1:] if ln.strip())
    if header is None:
        raise RuntimeError(f"system {sid}: no day in {start}..{end} was published")
    text = "\n".join([header, *body]) + "\n"
    path = OUT / f"system_{sid}.csv"
    path.write_text(text, encoding="utf-8")
    return {"file": path.relative_to(ROOT).as_posix(), "rows": len(body), "columns": header.count(",") + 1,
            "days_requested": len(days), "days_missing": missing,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "bytes": len(text.encode("utf-8")),
            "url_pattern": day_url(sid, d0).replace(d0.strftime("%Y_%m_%d"), "<YYYY_MM_DD>")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", type=int, nargs="*")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    meta = _get(METADATA_URL)
    (OUT / "systems.csv").write_bytes(meta or b"")
    import pandas as pd
    sysmeta = pd.read_csv(io.BytesIO(meta)) if meta else pd.DataFrame()
    for sid, (start, end, split, label) in SYSTEMS.items():
        if a.only and sid not in a.only:
            continue
        key = str(sid)
        if not a.force and key in manifest and manifest[key].get("file") and (ROOT / manifest[key]["file"]).exists():
            mf = OUT / f"system_{sid}_metadata.json"
            if not mf.exists():
                sm = _get(f"https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/system_metadata/{sid}_system_metadata.json")
                if sm:
                    mf.write_bytes(sm)
                    manifest[key]["system_metadata_file"] = mf.relative_to(ROOT).as_posix()
            manifest[key]["split"] = split          # a split change (retired / seen) is recorded; split_history kept
            print(f"system {sid}: present, kept")
            continue
        t = time.perf_counter()
        try:
            rec = fetch_system(sid, start, end)
        except RuntimeError as exc:                   # recorded, never silently skipped
            manifest[key] = {"system_id": sid, "span": [start, end], "split": split, "label": label,
                             "error": str(exc), "file": None}
            print(f"system {sid}: {exc}")
            continue
        row = sysmeta.loc[sysmeta["system_id"] == sid].head(1) if len(sysmeta) else pd.DataFrame()
        rec.update(system_id=sid, span=[start, end], split=split, label=label,
                   public_metadata=({k: (None if pd.isna(v) else v) for k, v in row.iloc[0].to_dict().items()}
                                    if len(row) else None),
                   licence=LICENCE, attribution=ATTRIBUTION, source=LANDING,
                   downloaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        sm = _get(f"https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/system_metadata/{sid}_system_metadata.json")
        if sm:                     # the published system record: nameplate power, coordinates, mount (answer keys)
            (OUT / f"system_{sid}_metadata.json").write_bytes(sm)
            rec["system_metadata_file"] = (OUT / f"system_{sid}_metadata.json").relative_to(ROOT).as_posix()
        manifest[key] = rec
        print(f"system {sid}: {rec['rows']:,} rows, {len(rec['days_missing'])} days missing, "
              f"{time.perf_counter() - t:.0f} s")
        man_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    for sid, spans in EXTRA_SPANS.items():
        for start, end in spans:
            key = f"{sid}_{start[:4]}"
            if not a.force and key in manifest and manifest[key].get("file") and (ROOT / manifest[key]["file"]).exists():
                print(f"system {key}: present, kept")
                continue
            rec = fetch_system(sid, start, end)
            src = OUT / f"system_{sid}.csv"
            extra = OUT / f"system_{sid}_{start[:4]}.csv"
            # fetch_system writes system_<id>.csv: move the extra span aside and restore the main span from git-free copy
            extra.write_bytes(src.read_bytes())
            rec["file"] = extra.relative_to(ROOT).as_posix()
            rec.update(system_id=sid, span=[start, end], split=SYSTEMS[sid][2], label=SYSTEMS[sid][3] + " (second span)",
                       licence=LICENCE, attribution=ATTRIBUTION, source=LANDING,
                       downloaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            manifest[key] = rec
            # the main span is fetched again so system_<id>.csv is exactly what the manifest's main record hashes
            main = fetch_system(sid, *SYSTEMS[sid][:2])
            if main["sha256"] != manifest[str(sid)]["sha256"]:
                raise RuntimeError(f"system {sid}: the main span changed on re-download")
            print(f"system {key}: {rec['rows']:,} rows")
            man_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    record_history(manifest)
    man_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    TRACKED.parent.mkdir(parents=True, exist_ok=True)
    TRACKED.write_text(json.dumps({"note": "written by scripts/conformance/fetch_public.py; the data files themselves "
                                           "are untracked (data/external/)", "systems": manifest}, indent=2,
                                  default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
