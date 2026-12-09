"""The conformance suite: every public and synthetic file through the real upload path, scored against its answer key.

    python scripts/conformance/fetch_public.py       # once: the public files (untracked)
    python scripts/conformance/make_synthetic.py     # once: the synthetic files and their keys
    python scripts/conformance/run_suite.py          # this: writes artifacts/conformance/results.json + RESULTS.md
    python scripts/conformance/run_suite.py --only b1_control b2_epoch     # a subset (results are NOT written)
    python scripts/conformance/run_suite.py --shard 0/3   (and 1/3, 2/3 in parallel), then --merge

Each file goes through ``src.ingestion.pipeline.ingest_upload``, the function the Data page calls: read and tidy,
the ingestion graph, metadata inference, the tier, training, registration, validation. Sites are registered under a
scratch directory (``data/external/conformance/sites/``), never the real registry. A person's answers are simulated
ONLY for coordinates (from the published metadata, recorded as such) and only to test the T3 check; capacity is never
confirmed for the suite, so every capacity number scored is the system's own proposal.

Scored against the key (``expect``):
  outcome         accepted vs refused (refusals: does the reason match?)
  tier            T0..T3
  mapping         per keyed field: the chosen source column is one the key accepts (a folded " [unit]" is ignored)
  metadata        per keyed item: resolution, timezone awareness, units, channel aggregation, coordinates in the file,
                  capacity within CAPACITY_RTOL of the published nameplate (the published value is DC nameplate)
  repairs         per injected repairable defect: the repair ladder's outcome
  end to end      accepted files: a site was registered with the keyed tier and the forecasts its tier permits exist
  forecast error  accepted files with a trained model: the model, PVWatts and the baselines on the site's own held-out
                  days, interval coverage, and n (from src.ingestion.validation.compare)

Held-out systems (split "held_out" in the fetch manifest) are reported separately. Every number in the written results
comes from this run; a metric with no file behind it is written "not measured" with the reason.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXT = ROOT / "data" / "external"
OUT = ROOT / "artifacts" / "conformance"
SCRATCH = EXT / "conformance" / "sites"
CAPACITY_RTOL = 0.30           # stated before any run: AC or DC power, inverter and wiring losses, soiling, degradation

# Answer keys for the PUBLIC files. Field labels are read from the PVDAQ column names (the published data dictionary's
# vocabulary: ac_power, dc_power, poa_irradiance, module_temp, ambient_temp); capacity and coordinates are the
# published system metadata (system_<id>_metadata.json). Written before the suite was first run on the held-out files.
POWER_TOTAL = ["ac_power_total", "dc_power_total"]
REAL_KEYS = {
    1429: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": POWER_TOTAL,
                                     "irradiance": ["poa_irradiance", "poa_irradiance_refcell1",
                                                    "poa_irradiance_refcell2"],
                                     "module_temp": [f"module_temp_{i}" for i in range(1, 9)],
                                     "ambient_temp": ["ambient_temp"]},
           "metadata": {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False,
                        "channels_aggregated": True}},
    1422: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": POWER_TOTAL,
                                     "irradiance": ["poa_irradiance", "poa_irradiance_refcell1",
                                                    "poa_irradiance_refcell2"],
                                     "module_temp": [f"module_temp_{i}" for i in range(2, 9)]},
           "metadata": {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False,
                        "channels_aggregated": True},
           "note": "ambient_temp is -1000 (a sentinel) on every row and module_temp_1 is the 3276.7 overflow value: "
                   "neither is a valid mapping"},
    1403: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": POWER_TOTAL,
                                     "irradiance": ["poa_irradiance", "poa_irradiance_refcell1",
                                                    "poa_irradiance_refcell2"],
                                     "module_temp": [f"module_temp_{i}" for i in range(1, 9)],
                                     "ambient_temp": ["ambient_temp"]},
           "metadata": {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False,
                        "channels_aggregated": True}},
    1199: {"tier": "T0", "mapping": {"timestamp": ["measured_on"], "power": ["ac_power", "dc_power"]},
           "metadata": {"resolution_min": 5, "timezone_aware": False, "coordinates_in_file": False},
           "note": "no irradiance column: inverter temperatures are not module or ambient temperature"},
    2: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["dc_power"],
                                  "irradiance": ["poa_irradiance"], "module_temp": ["module_temp"]},
        "metadata": {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False}},
    1230: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["dc_power"],
                                     "irradiance": ["poa_irradiance"],
                                     "ambient_temp": ["ambient_temp_1_f", "ambient_temp_2_f", "ambient_temp_f"]},
           "metadata": {"resolution_min": 15, "timezone_aware": False, "coordinates_in_file": False,
                        "units": {"ambient_temp": "°F"}}},
    1207: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["dc_power"],
                                     "irradiance": ["poa_irradiance", "poa_irradiance_cs300_1",
                                                    "poa_irradiance_cs300_2", "poa_irradiance_lp02_2"],
                                     "module_temp": ["module_temp"]},
           "metadata": {"resolution_min": 10, "timezone_aware": False, "coordinates_in_file": False},
           "note": "a two-axis tracker (the published mount record says fixed); a stated total and six string channels"},
    1423: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": POWER_TOTAL,
                                     "irradiance": ["poa_irradiance", "poa_irradiance_refcell1",
                                                    "poa_irradiance_refcell2"],
                                     "module_temp": [f"module_temp_{i}" for i in range(1, 9)],
                                     "ambient_temp": ["ambient_temp"]},
           "metadata": {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False,
                        "channels_aggregated": True}},
    1239: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["ac_power_metered_kw",
                                                                             "power_from_energy_W"],
                                     "irradiance": ["poa_irradiance"], "module_temp": ["module_temp_f"],
                                     "ambient_temp": ["ambient_temp_f"], "wind_speed": ["wind_speed_mph"]},
           "metadata": {"resolution_min": 15, "timezone_aware": False, "coordinates_in_file": False,
                        "units": {"ambient_temp": "°F", "module_temp": "°F", "wind_speed": "mph"}}},
    4: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["ac_power", "dc_power"],
                                  "irradiance": ["poa_irradiance"], "ambient_temp": ["ambient_temp"],
                                  "module_temp": [f"module_temp_{i}" for i in range(1, 9)] + ["module_temp"]},
        "metadata": {"timezone_aware": False, "coordinates_in_file": False},
        "note": "KEY CORRECTED after the second run: it was written as T0 (no irradiance) from a header seen during "
                "selection, but the 2012 file's own header has poa_irradiance__313, ambient_temp__320 and module "
                "temperatures, so it is T2. The system's answer did not change; only the key did. Resolution not "
                "keyed (the file was never opened before the run)."},
    # ---- the FRESH held-out set: keys written AFTER the code freeze (artifacts/conformance/freeze.json) from each file's
    # header, its timestamps (step, zone) and its published system record; no result had been seen
    4902: {"tier": "T2", "mapping": {"timestamp": ["measured_on"],
                                     "power": ["ac_power_inv_14538", "ac_power_meter_1864", "dc_power_inv_14538",
                                               "ac_power_other_meter_1864", "shuntpdc_kw_avg", *POWER_TOTAL],
                                     "irradiance": ["irradiance_poa_o_2203", "irradiance_poa_o_2204",
                                                    "irradiance_poa_o_2206", "irradiance_ghi_o_2202"],
                                     "module_temp": ["temperature_module_o_2206"],
                                     "ambient_temp": ["temperature_ambient_o_2205", "temperature_ambient_o_2206"]},
           "metadata": {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False},
           "note": "a 271 kW ground array with inverter, meter and shunt channels of power"},
    1418: {"tier": "T2", "mapping": {"timestamp": ["measured_on"],
                                     "power": ["ac_power", "ac_power_1_kwac", "ac_power_2_kwac", "ac_power_3_kwac",
                                               *POWER_TOTAL],
                                     "irradiance": ["poa_irradiance_sun"], "module_temp": ["module_temp_f_temp2"],
                                     "ambient_temp": ["ambient_temp_f_tempf"], "wind_speed": ["wind_speed_mph_windspeed"]},
           "metadata": {"resolution_min": 15, "timezone_aware": False, "coordinates_in_file": False,
                        "units": {"ambient_temp": "°F", "module_temp": "°F", "wind_speed": "mph"}}},
    1416: {"tier": "T0", "mapping": {"timestamp": ["measured_on"],
                                     "power": ["real_power_kw", "dc_power", "real_power_pha_kw", *POWER_TOTAL]},
           "metadata": {"resolution_min": 5 / 60, "timezone_aware": False, "coordinates_in_file": False},
           "note": "no irradiance column (inverter and meter data only): T0; a 5-second record of 707,328 rows"},
    1229: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["dc_power"],
                                     "irradiance": ["poa_irradiance", "poa_irradiance_south_array",
                                                    "poa_irradiance_west_array", "gh_irradiance"],
                                     "module_temp": ["module_temp_south_f", "module_temp_west_f"],
                                     "wind_speed": ["wind_speed_mph"]},
           "metadata": {"resolution_min": 15, "timezone_aware": False, "coordinates_in_file": False,
                        "units": {"module_temp": "°F", "wind_speed": "mph"}}},
    1256: {"tier": "T0", "mapping": {"timestamp": ["measured_on"],
                                     "power": ["w_avg", "ppv_avg", "power_from_energy_W"]},
           "metadata": {"resolution_min": 5, "timezone_aware": False, "coordinates_in_file": False},
           "note": "no irradiance column: T0. w_avg is the plant's power (W); wh_sum is its energy"},
    1219: {"tier": "T0", "mapping": {"timestamp": ["measured_on"],
                                     "power": ["w_avg", "ppv_avg", "power_from_energy_W"]},
           "metadata": {"resolution_min": 5, "timezone_aware": False, "coordinates_in_file": False},
           "note": "no irradiance column: T0. Timestamps carry seconds (23:03:49): the step is 5 min with jitter"},
    1431: {"tier": "T2", "mapping": {"timestamp": ["measured_on"], "power": ["ac_power"],
                                     "irradiance": ["poa_irradiance"], "module_temp": ["module_temp"],
                                     "ambient_temp": ["ambient_temp"]},
           "metadata": {"resolution_min": 15, "timezone_aware": False, "coordinates_in_file": False},
           "note": "a single-axis tracker, 1083 kW"},
}


def _strip(col) -> str:
    from src.schema import base_name
    c = str(col)
    if c.endswith("]") and " [" in c:
        c = c[: c.rindex(" [")]
    return base_name(c)


def _match(chosen, accepted: list) -> bool:
    if chosen is None:
        return False
    c = _strip(chosen)
    return any(c == _strip(a) or c.rstrip("_") == _strip(a) for a in accepted)


def score_file(k: dict, rec: dict) -> dict:
    """Compare one run record with its key. Every comparison is a row: (kind, item, expected, got, ok)."""
    rows = []
    exp = k["expect"]
    accepted = rec.get("outcome") == "accepted"
    if exp["outcome"] == "refuse":
        reason = (rec.get("refusal") or {}).get("detail", "") + " " + (rec.get("refusal") or {}).get("rule", "")
        ok = (not accepted) and (exp.get("refusal") or "").lower() in reason.lower()
        rows.append(("outcome", "refused", f"refuse ({exp.get('refusal')})",
                     ("accepted" if accepted else f"refused: {reason.strip()[:160]}"), ok))
        return {"rows": rows}
    rows.append(("outcome", "accepted", "accept", "accepted" if accepted else
                 f"refused: {(rec.get('refusal') or {}).get('rule')}: {(rec.get('refusal') or {}).get('detail', '')[:160]}",
                 accepted))
    if not accepted:
        return {"rows": rows}
    # the FILE's tier (what it measures) against the key; the SITE's tier (T3 needs real coordinates and a forecast
    # answer for them) against ``site_tier`` when the key states one
    ft = rec.get("file_tier", rec.get("tier"))
    rows.append(("tier", "file tier", exp.get("tier"), ft, ft == exp.get("tier")))
    want_site = exp.get("site_tier") or exp.get("tier")
    if exp.get("site_tier"):
        rows.append(("tier", "site tier (T3 check)", want_site, rec.get("tier"), rec.get("tier") == want_site))
    mp = rec.get("mapping") or {}
    for field, acc in (exp.get("mapping") or {}).items():
        rows.append(("mapping", field, acc, mp.get(field), _match(mp.get(field), acc)))
    md = rec.get("metadata_scored") or {}
    for item, want in (exp.get("metadata") or {}).items():
        got = md.get(item)
        if item == "capacity_w":
            ok = got is not None and abs(got - want) <= CAPACITY_RTOL * want
            if got is None and md.get("capacity_declined"):   # not a wrong number, but not the right one either
                got = "declined (asked the person): " + md["capacity_declined"][:200]
        elif item == "units":
            for f, u in want.items():
                rows.append(("metadata", f"unit:{f}", u, (md.get("units") or {}).get(f),
                             (md.get("units") or {}).get(f) == u))
            continue
        elif item == "resolution_min" and want == "irregular":
            ok = got == "irregular"
        elif item == "resolution_min" and isinstance(want, (int, float)) and isinstance(got, (int, float)):
            ok = abs(got - want) * 60 < 0.5          # the same step to the second (5/60 min vs a rounded 0.0833)
        elif item == "first_timestamp":
            ok = got is not None and str(got)[:16] == str(want)[:16]
        else:
            ok = got == want
        rows.append(("metadata", item, want, got, ok))
    reps = {r["defect"]: r["outcome"] for r in rec.get("repairs") or [] if r.get("outcome") not in ("none found",)}
    for defect, want in (exp.get("repairs") or {}).items():
        got = reps.get(defect, "none found")
        # a defect the file is too short to test: the right answer is to SAY so ("not testable"), counted apart from
        # repair success so a declared-untestable case never inflates it
        rows.append(("untestable" if want == "not testable" else "repair", defect, want, got, got == want))
    e2e = bool(rec.get("site_id")) and rec.get("tier") == want_site and bool(rec.get("forecast_ok"))
    rows.append(("end_to_end", "upload -> site -> forecast", f"site, {want_site}, forecasts",
                 f"site={rec.get('site_id')}, tier={rec.get('tier')}, forecasts={rec.get('forecast_ok')}", e2e))
    return {"rows": rows}


def run_one(path: Path, name: str, coords: dict | None) -> dict:
    from src.ingestion.pipeline import ingest_upload
    t = time.perf_counter()
    try:
        rec = ingest_upload(path.read_bytes(), path.name, site_hint=name, answers=None, coords_for_t3=coords)
    except Exception as exc:  # noqa: BLE001  (an ERROR of the system, recorded, never counted as a refusal)
        rec = {"outcome": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
    rec["seconds"] = round(time.perf_counter() - t, 1)
    return rec


def generated_keys() -> dict:
    """The NEW held-out set's keys, GENERATED from published metadata (scripts/conformance/heldout_keys.py) and
    committed before the code freeze; never written by hand."""
    p = OUT / "keys" / "held_out_selection.json"
    if not p.exists():
        return {}
    return {int(c["system"]): c["key"] for c in json.loads(p.read_text(encoding="utf-8"))["selected"]}


def files() -> list[dict]:
    out = []
    man = json.loads((EXT / "pvdaq" / "manifest.json").read_text(encoding="utf-8"))
    for sid, k in {**REAL_KEYS, **{s: g for s, g in generated_keys().items() if s not in REAL_KEYS}}.items():
        m = man.get(str(sid)) or {}
        if not m.get("file"):
            continue
        mf = EXT / "pvdaq" / f"system_{sid}_metadata.json"
        meta = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        cap = float(meta["System"]["power"]) * 1000.0 if meta.get("System", {}).get("power") else None
        lat, lon = (float(meta["Site"]["latitude"]), float(meta["Site"]["longitude"])) if meta.get("Site") else (None,
                                                                                                                None)
        key = {"name": f"pvdaq_{sid}", "source": f"pvdaq:{sid} ({m.get('label')})", "split": m["split"],
               "defect": "none (real file as published)", "format": "csv",
               "expect": {"outcome": "accept", "tier": k["tier"],
                          # published coordinates are entered for the T3 check: a T2 file's site should reach T3
                          "site_tier": "T3" if k["tier"] == "T2" and lat is not None else k["tier"],
                          "mapping": k["mapping"],
                          "metadata": {**k["metadata"], **({"capacity_w": cap} if cap else {})},
                          "repairs": {}, "refusal": None}, "note": k.get("note", "")}
        out.append({"key": key, "path": ROOT / m["file"], "coords": {"latitude": lat, "longitude": lon}})
    for j in sorted((EXT / "synthetic").glob("*.json")):
        k = json.loads(j.read_text(encoding="utf-8"))
        e = k["expect"]
        if e.get("tier") == "T2" and (e.get("metadata") or {}).get("coordinates_in_file") and not e.get("site_tier"):
            e["site_tier"] = "T3"      # coordinates stated in the file are real: a T2 file's site reaches T3
        out.append({"key": k, "path": ROOT / k["file"], "coords": None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--split", choices=("dev", "held_out", "all"), default="all")
    ap.add_argument("--shard", help="k/n: run every n-th file starting at k (parallel processes), then --merge")
    ap.add_argument("--merge", action="store_true", help="merge the shards' partial results and write the report")
    a = ap.parse_args(argv)
    if a.merge:
        return merge()
    # no person is present to answer the coordinate notice (src.privacy): the suite sends only PUBLISHED coordinates
    # (the PVDAQ system records, and the same published values written into the synthetic files), so it switches
    # asking off for its own process, explicitly; a value already set in the environment is kept, and the mode used is
    # written into the results
    os.environ.setdefault("SOLAR_COORDINATE_SHARING", "always")
    from src.config import CFG
    import shutil
    if SCRATCH.exists() and not a.only and not a.shard:
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    object.__setattr__(CFG, "MODELS_DIR", SCRATCH)            # never the real registry
    results = []
    todo = [f for f in files() if (a.split == "all" or f["key"]["split"] == a.split)
            and (not a.only or f["key"]["name"] in a.only)]
    partial = EXT / "conformance" / "partial.json"
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        todo = todo[k::n]
        partial = EXT / "conformance" / f"partial_{k}_of_{n}.json"
    for f in todo:
        k = f["key"]
        print(f"{k['name']:38s} ...", end="", flush=True)
        rec = run_one(f["path"], k["name"], f["coords"])
        sc = score_file(k, rec)
        ok = sum(r[4] for r in sc["rows"])
        print(f" {rec.get('outcome')}, tier {rec.get('tier')}, {ok}/{len(sc['rows'])} checks, {rec['seconds']} s")
        results.append({"key": k, "record": {kk: v for kk, v in rec.items() if kk != "traceback"},
                        "error_traceback": rec.get("traceback"), "score": sc})
        (EXT / "conformance").mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    if a.only or a.shard:
        print("subset or shard run: results not written" + (" (run --merge when every shard is done)" if a.shard
                                                            else ""))
        return 0
    return write(results)


def merge() -> int:
    """Join the shards' partial results (each shard is a disjoint slice of the same file list)."""
    parts = sorted((EXT / "conformance").glob("partial_*_of_*.json"))
    ns = {p.stem.split("_of_")[1] for p in parts}
    if len(ns) != 1 or len(parts) != int(next(iter(ns))):
        raise SystemExit(f"incomplete shards: {[p.name for p in parts]}")
    results = [r for p in parts for r in json.loads(p.read_text(encoding="utf-8"))]
    keys = {f["key"]["name"]: f["key"] for f in files()}
    order = {n: i for i, n in enumerate(keys)}
    for r in results:                  # scored again with the CURRENT keys: scoring reads only the record and the key
        r["key"] = keys[r["key"]["name"]]
        r["score"] = score_file(r["key"], {**r["record"], "traceback": None})
    results.sort(key=lambda r: order.get(r["key"]["name"], 1e9))
    missing = sorted(set(order) - {r["key"]["name"] for r in results})
    if missing:
        raise SystemExit(f"files with no result: {missing}")
    return write(results)


def write(results: list) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    body = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "capacity_rtol": CAPACITY_RTOL,
            "coordinate_sharing": {"mode": os.environ.get("SOLAR_COORDINATE_SHARING", "ask"),
                                   "why": "the suite sends only published PVDAQ coordinates to Open-Meteo (T3 check)"},
            "files": results}
    (OUT / "results.json").write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    from scripts.conformance.report import write_report
    write_report(body, OUT / "RESULTS.md")
    print(f"wrote {OUT.relative_to(ROOT)}/results.json and RESULTS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
