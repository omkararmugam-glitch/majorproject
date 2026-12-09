"""Answer keys generated AUTOMATICALLY from PVDAQ's published metadata, never from a data file.

    python scripts/conformance/heldout_keys.py --calibrate          # generated vs hand-written keys, development only
    python scripts/conformance/heldout_keys.py --select N --out F   # choose N untouched systems and write their keys

Sources (OEDI PVDAQ data lake, CC BY 4.0, https://data.openei.org/submissions/4568):
  pvdaq/csv/systems.csv                                   names and places (candidate pool)
  pvdaq/csv/system_metadata/<id>_system_metadata.json     capacity (System.power, kW), coordinates, Koppen climate,
                                                          mounts, inverters
  pvdaq/parquet/metrics/metrics__system_<id>__part000.parquet
                                                          one row per measured channel: standard_name (the CSV column
                                                          name), common_name (the quantity), units (AFTER calc_scale)
  pvdaq/csv/pvdata/system_id=<id>/year=<y>/month=<m>/...  the S3 LISTING only (which months exist, file sizes)

The key is a function of those records alone:
  mapping   power: channels whose common_name is 'AC power' or 'DC power' in a power unit (W, kW, '-'), plus the plant
            totals the channel step writes; irradiance: 'Irradiance POA' / 'Irradiance GHI' in W/m^2; module
            temperature: 'Temperature module' / 'panel' / 'backsheet'; ambient: 'Temperature ambient'; wind: 'Wind speed'
  tier      T0 power only; T1 + irradiance; T2 + a temperature or wind channel (src.ingestion.tiers)
  units     the RAW unit in the file = the published unit undone by calc_scale (W with calc_scale 1000 -> kW; m/s with
            calc_scale 0.44704 -> mph); a temperature unit is keyed only where the record states F
  metadata  capacity = System.power x 1000 W; PVDAQ CSV timestamps are naive (no offset) and carry no coordinates
A system whose key cannot be derived (no power channel, irradiance only in mV, no capacity) is not selected, and the
reason is recorded. Resolution is not keyed: the published record does not state it.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LAKE = "https://oedi-data-lake.s3.amazonaws.com"
UA = {"User-Agent": "solar-prediction-conformance/1.0"}
CACHE = ROOT / "data" / "external" / "pvdaq" / "published"
POWER_TOTAL = ["ac_power_total", "dc_power_total"]

POWER_Q = {"AC power", "DC power"}
POWER_UNITS = {"W", "kW", "MW", "-"}
IRR_Q = {"Irradiance POA", "Irradiance GHI"}
MODULE_Q = {"Temperature module", "Temperature panel", "Temperature backsheet"}
AMBIENT_Q = {"Temperature ambient"}
WIND_Q = {"Wind speed"}


def get(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            return r.read()
    except Exception:  # noqa: BLE001 - a missing record is a reason, recorded by the caller
        return None


def published(sid: int) -> tuple[dict | None, list[dict] | None]:
    """(system metadata, metrics rows), cached under data/external/pvdaq/published/ (untracked, like the data)."""
    import pandas as pd
    CACHE.mkdir(parents=True, exist_ok=True)
    mf, xf = CACHE / f"{sid}_system_metadata.json", CACHE / f"{sid}_metrics.json"
    if not mf.exists():
        b = get(f"{LAKE}/pvdaq/csv/system_metadata/{sid}_system_metadata.json")
        if b:
            mf.write_bytes(b)
    if not xf.exists():
        b = get(f"{LAKE}/pvdaq/parquet/metrics/metrics__system_{sid}__part000.parquet")
        if b:
            d = pd.read_parquet(io.BytesIO(b))
            xf.write_text(d.to_json(orient="records"), encoding="utf-8")
    meta = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else None
    mets = json.loads(xf.read_text(encoding="utf-8")) if xf.exists() else None
    return meta, mets


def _raw_unit(units: str, scale) -> str:
    s = float(scale) if scale not in (None, "") else 1.0
    if units == "W" and abs(s - 1000) < 1e-9:
        return "kW"
    if units == "m/s" and abs(s - 0.44704) < 1e-6:
        return "mph"
    if units in ("-", "", None):
        return "unknown"
    return units


def key_from_metadata(sid: int, meta: dict | None, metrics: list[dict] | None) -> tuple[dict | None, str]:
    """(key, why) from the published records only; (None, reason) when no key can be derived."""
    if not meta or not (meta.get("System") or {}).get("power"):
        return None, "no published capacity (System.power)"
    if not metrics:
        return None, "no published metrics table"
    by = {}
    for r in metrics:
        by.setdefault(r.get("common_name") or "", []).append(r)
    power = [r for q in POWER_Q for r in by.get(q, []) if (r.get("units") or "-") in POWER_UNITS]
    if not power:
        return None, "no AC/DC power channel in a power unit"
    irr = [r for q in IRR_Q for r in by.get(q, []) if r.get("units") == "W/m^2"]
    irr_mv = [r for q in IRR_Q for r in by.get(q, []) if r.get("units") == "mV"]
    if irr_mv and not irr:
        return None, "irradiance published only in mV (a sensor voltage: no key can say what the code should map)"
    mod = [r for q in MODULE_Q for r in by.get(q, [])]
    amb = [r for q in AMBIENT_Q for r in by.get(q, [])]
    wind = [r for q in WIND_Q for r in by.get(q, [])]
    tier = "T0" if not irr else "T2" if (mod or amb or wind) else "T1"
    names = lambda rows: sorted({r["standard_name"] for r in rows})  # noqa: E731
    mapping = {"timestamp": ["measured_on"], "power": names(power) + POWER_TOTAL}
    if irr:
        mapping["irradiance"] = names(irr)
    if mod and irr:
        mapping["module_temp"] = names(mod)
    if amb and irr:
        mapping["ambient_temp"] = names(amb)
    if wind and irr:
        mapping["wind_speed"] = names(wind)
    units = {}
    pu = {_raw_unit(r.get("units"), r.get("calc_scale")) for r in power} - {"unknown"}
    if len(pu) == 1 and pu != {"W"}:
        units["power"] = pu.pop()
    if wind and irr:
        wu = {_raw_unit(r.get("units"), r.get("calc_scale")) for r in wind}
        if wu == {"mph"}:
            units["wind_speed"] = "mph"
    for field, rows in (("module_temp", mod), ("ambient_temp", amb)):
        tu = {r.get("units") for r in rows}
        if rows and irr and tu <= {"F", "degF", "°F"}:
            units[field] = "°F"
    md = {"timezone_aware": False, "coordinates_in_file": False}
    if units:
        md["units"] = units
    inv = len((meta.get("Inverters") or {}))
    return {"tier": tier, "mapping": mapping, "metadata": md,
            "published": {"capacity_kw": float(meta["System"]["power"]), "climate": (meta.get("Site") or {}).get(
                "climate_type"), "inverters": inv, "power_channels": len(power)},
            "note": "key GENERATED from the published metadata (scripts/conformance/heldout_keys.py)"}, "ok"


def calibrate() -> int:
    """Generated vs hand-written keys on DEVELOPMENT systems only: how far a metadata key can be trusted."""
    from scripts.conformance.run_suite import REAL_KEYS, _match
    rows = []
    for sid, hk in REAL_KEYS.items():
        meta, mets = published(sid)
        gk, why = key_from_metadata(sid, meta, mets)
        if gk is None:
            rows.append((sid, hk["tier"], None, why, ""))
            continue
        diff = []
        for f, cols in hk["mapping"].items():
            g = gk["mapping"].get(f, [])
            if not any(_match(c, g) for c in cols):       # the scorer's own comparison (base names)
                diff.append(f"{f}: hand {cols[:3]} vs generated {g[:3]}")
        rows.append((sid, hk["tier"], gk["tier"], "; ".join(diff) or "mapping agrees", gk["metadata"].get("units")))
    for r in rows:
        print(*r, sep=" | ")
    agree = sum(1 for r in rows if r[1] == r[2])
    print(f"tier agrees on {agree}/{len(rows)} development systems")
    return 0


def months(sid: int) -> list[tuple[int, int, int]]:
    """[(year, month, bytes)] published for a system, from the S3 listing only (never a file's contents)."""
    out, token = {}, None
    while True:
        url = f"{LAKE}/?list-type=2&prefix=pvdaq/csv/pvdata/system_id={sid}/" + (
            f"&continuation-token={urllib.request.quote(token)}" if token else "")
        b = get(url)
        if not b:
            break
        x = b.decode("utf-8", "replace")
        for k, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x):
            m = re.search(r"year=(\d+)/month=(\d+)/", k)
            if m:
                ym = (int(m.group(1)), int(m.group(2)))
                out[ym] = out.get(ym, 0) + int(size)
        t = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not t:
            break
        token = t.group(1)
    return [(y, m, s) for (y, m), s in sorted(out.items())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--select", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.calibrate:
        return calibrate()
    if a.select:
        from scripts.conformance.select_heldout import select
        res = select(a.select)
        res["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {a.out}: {len(res['selected'])} systems selected, {len(res['not_selected'])} candidates "
              "not selected (reasons recorded)")
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
