"""Choose untouched PVDAQ systems for a held-out set, from published metadata and the S3 listing alone.

Called by ``heldout_keys.py --select N``. Nothing here opens a data file: the attributes used are
  size        System.power (kW)                      buckets: < 5, 5-50, 50-500, >= 500 kW
  climate     Site.climate_type (Koppen)             its first letter: A tropical, B arid, C temperate, D continental
  naming      the metrics' standard_name pattern     'id suffix' (name__1234), 'unit in name' (a _f / _mph / _kw
                                                     token), 'instrument id' (name_o_1234), 'short' (w_avg, a_avg)
  resolution  bytes per channel per day (S3 listing) buckets: a proxy for the logging step, stated as a proxy
  place       Site latitude/longitude (0.5 degree    so one site cannot fill the set
              cells; the name's stem if none)
Greedy: each pick maximises the sum over attributes of 1 / (1 + times its value was already picked), so every value
is covered first and picks then keep spreading (ties: the lower system id). Duplicate rows in systems.csv are read
once. A system already used
anywhere in this project (scripts/conformance/fetch_public.py SYSTEMS, EXTRA_SPANS) is never a candidate.
"""
from __future__ import annotations

import csv
import io
import re

from scripts.conformance.heldout_keys import LAKE, get, key_from_metadata, months, published

MAX_SPAN_BYTES = 120_000_000         # a 2-month span larger than this is skipped (download and run time)
MAX_CANDIDATES = 400


def _size(kw: float) -> str:
    return "<5 kW" if kw < 5 else "5-50 kW" if kw < 50 else "50-500 kW" if kw < 500 else ">=500 kW"


def _naming(names: list[str]) -> str:
    toks = " ".join(names).lower()
    if re.search(r"_o_\d+", toks):
        return "instrument id"
    if re.search(r"(^|_)(f|mph|kw|kwac|wm2)(_|$)", " ".join(n.lower() for n in names).replace(" ", "_")):
        return "unit in name"
    if all(len(re.sub(r"__\d+$", "", n)) <= 6 for n in names):
        return "short"
    return "id suffix"


def _resolution(bytes_per_day: float, channels: int) -> str:
    b = bytes_per_day / max(channels, 1)
    return "proxy: fine" if b > 60_000 else "proxy: medium" if b > 8_000 else "proxy: coarse"


def _place(meta: dict, name: str) -> str:
    """Site from the published coordinates (0.5 degree cells); the name's stem when none are published."""
    site = (meta or {}).get("Site") or {}
    try:
        return f"{round(float(site['latitude']) * 2) / 2},{round(float(site['longitude']) * 2) / 2}"
    except (KeyError, TypeError, ValueError):
        return re.sub(r"^\[\d+\]\s*", "", name).split(" - ")[0].split(",")[0].strip().lower() or "?"


def _span(sid: int, ms: list[tuple[int, int, int]]):
    pairs = []
    for (y1, m1, s1), (y2, m2, s2) in zip(ms, ms[1:]):
        if (y2 * 12 + m2) - (y1 * 12 + m1) == 1 and min(s1, s2) > 0 and s1 + s2 <= MAX_SPAN_BYTES:
            pairs.append(((y1, m1, s1), (y2, m2, s2)))
    if not pairs:
        return None
    full = sorted(pairs, key=lambda p: -min(p[0][2], p[1][2]))[: max(1, len(pairs) // 2)]   # the fuller half
    return sorted(full)[sid % len(full)]                                                       # season varies by id


def select(n: int) -> dict:
    from scripts.conformance.fetch_public import EXTRA_SPANS, SYSTEMS
    used = set(SYSTEMS) | set(EXTRA_SPANS)
    rows = list(csv.DictReader(io.StringIO(get(f"{LAKE}/pvdaq/csv/systems.csv").decode("utf-8", "replace"))))
    pool, rejected, seen = [], [], set()
    for r in rows[:MAX_CANDIDATES]:
        sid = int(r["system_id"])
        if sid in used or sid in seen:        # systems.csv can list a system more than once
            continue
        seen.add(sid)
        meta, mets = published(sid)
        key, why = key_from_metadata(sid, meta, mets)
        if key is None:
            rejected.append({"system": sid, "why": why})
            continue
        ms = months(sid)
        span = _span(sid, ms)
        if span is None:
            rejected.append({"system": sid, "why": "no two consecutive published months within the size limit"})
            continue
        (y1, m1, s1), (y2, m2, s2) = span
        days = 61
        attrs = {"size": _size(key["published"]["capacity_kw"]),
                 "climate": (key["published"]["climate"] or "?")[:1] or "?",
                 "naming": _naming([m["standard_name"] for m in mets]),
                 "resolution": _resolution((s1 + s2) / days, len(mets)),
                 "tier": key["tier"],
                 "place": _place(meta, r["system_public_name"])}
        pool.append({"system": sid, "label": f"{r['system_public_name']}, {r['site_location']}",
                     "span": [f"{y1}-{m1:02d}-01", f"{y2}-{m2:02d}-01"], "span_bytes": s1 + s2, "attrs": attrs,
                     "key": key})
    attrs_used = ("size", "climate", "naming", "resolution", "tier", "place")
    counts = {a: {} for a in attrs_used}

    def spread(c):      # rarer values score higher, so picks keep spreading after every value is covered once
        return sum(1.0 / (1 + counts[a].get(c["attrs"][a], 0)) for a in attrs_used)

    chosen = []
    while len(chosen) < n and pool:
        best = max(pool, key=lambda c: (spread(c), -c["system"]))
        pool.remove(best)
        chosen.append(best)
        for a in attrs_used:
            counts[a][best["attrs"][a]] = counts[a].get(best["attrs"][a], 0) + 1
    covered = {a: set(v) for a, v in counts.items()}
    for c in pool:
        rejected.append({"system": c["system"], "why": "not needed: the greedy spread was complete"})
    return {"selected": chosen, "not_selected": rejected, "coverage": {a: sorted(v) for a, v in covered.items()},
            "rules": __doc__}
