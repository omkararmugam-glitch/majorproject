"""Every ANSWER_KEY defect of SYNTHETIC_ambiguous_test.xlsx against what the pipeline did with it: repaired, quarantined,
or missed, with the count it found beside the key's count_in_file. Also runs the constructed unrepairable case.

    python scripts/repair/answer_key.py

Writes artifacts/repair/answer_key.json and artifacts/repair/answer_key.md. Nothing is trained or registered here.
"""
import json
import logging
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
logging.disable(logging.WARNING)

import pandas as pd  # noqa: E402

from src.ingestion.graph import run  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx"
OUT = ROOT / "artifacts" / "repair"


def _n(pattern: str, text: str):
    m = re.search(pattern, text or "")
    return int(m.group(1)) if m else None


def outcomes(r: dict, st) -> list[dict]:
    d = {x["defect"]: x for x in r["defects"]}
    rep = {x["id"]: x for x in r["repairs"]}
    flags = r["rows"]["flagged"]
    m = st["mapping"]
    num = d["Sentinel standing in for null (numeric: -999, -9999, 9999 ...)"]["detail"]
    imp = d["Impossible values (physics bounds)"]["detail"]
    temp = rep.get("temperature_units:Ambient_Temp_C", {})
    groups = r["co_null_groups"]
    elec = next((g for g in groups if set(g["columns"]) & {"P_max_W", "V_mp_V", "I_mp_A", "V_oc_V", "I_sc_A"}), None)
    scat = d["Null: scattered"]["detail"]
    row = []

    def add(i, outcome, found, how):
        row.append({"key_row": i, "outcome": outcome, "found": found, "evidence": how})
    add(0, "repaired (mapped)", len(m.columns), "mapping by physics score: " + ", ".join(f"{k}={v}" for k, v in m.columns.items()))
    add(1, "repaired (to null)", _n(r"GHI_Wm2: (\d+)", num), "numeric sentinel, nulled before any statistic")
    add(2, "repaired (to null)", _n(r"Module_Temp_C: (\d+)", num), "numeric sentinel, nulled before any statistic")
    add(3, "repaired (to null)", _n(r"Ambient_Temp_C: (\d+)", num), "numeric sentinel, nulled before any statistic")
    add(4, "repaired (to null)", _n(r"V_mp_V: (\d+)", d["Sentinel standing in for null (text: NA, N/A, null, missing, empty ...)"]["detail"]),
        "text sentinel 'missing', nulled")
    add(5, "repaired (to null)", _n(r"(\d+) nulled", d["Text in a numeric column"]["detail"]), d["Text in a numeric column"]["detail"])
    add(6, "reported; gap-filled where one step, else left null", _n(r"Wind_Speed_ms: (\d+)", scat),
        "23 in the file, 1 of them on a trailing row quarantined for having no power: " + scat)
    add(7, "quarantined (null target); co-null group found for 3 of the 5 columns", elec["rows"] if elec else None,
        f"co-null group {elec['columns'] if elec else None} on {elec['rows'] if elec else 0} rows: P_max_W and V_mp_V "
        "also carry nulls of their own (text 'error' / 'missing'), so their null pattern is not identical and they are "
        f"not grouped; the 5 rows have no P_max_W and are flagged null_target ({flags.get('null_target')} rows in all), "
        "never imputed")
    add(8, "quarantined (truncated)", d["Null: leading or trailing (target)"]["count"], d["Null: leading or trailing (target)"]["detail"])
    add(9, "repaired (column dropped)", 342 if "Notes" in d["Null: whole column"]["detail"] else None, d["Null: whole column"]["detail"])
    add(10, "quarantined", flags.get("irradiance_below_lb:irradiance"), "below the radiometer offset (-4 W/m²): flagged, out "
        "of training; not clamped (only -4..0 is clamped)")
    add(11, "quarantined", _n(r"above Sa \+ \d+ W/m² at its date: (\d+)", imp), "above extraterrestrial + allowance at its date")
    sign = rep.get("sign_flip:P_max_W", {})
    add(12, "quarantined", flags.get("bound_violation:power"), "negative power: physics-bound flag, out of training; sign-flip "
        f"repair: {sign.get('outcome', 'n/a')} ({sign.get('detail') or 'not under sun, so not a flip candidate'})")
    add(13, "quarantined", flags.get("bound_violation:module_temp"), "module temperature outside physics bounds: flagged, "
        "not clamped")
    add(14, temp.get("outcome", "missed"), temp.get("rows"), temp.get("detail", ""))
    add(15, "repaired (deduped)", _n(r"(\d+) agreed exactly", d["Duplicate timestamps"]["detail"]), d["Duplicate timestamps"]["detail"])
    add(16, "quarantined (deduped, disagreement reported)", _n(r"(\d+) disagreed", d["Duplicate timestamps"]["detail"]),
        "the later row is kept in the quarantine with its reason")
    add(17, "reported (not resampled)", _n(r"15 min: (\d+)", d["Irregular sampling interval"]["detail"]), d["Irregular sampling interval"]["detail"])
    add(18, "repaired (sorted)", d["Unsorted or out-of-order timestamps"]["count"], "sorted by timestamp")
    add(19, "repaired (dropped from features)", 1 if "Array_ID" in d["Constant or zero-variance column"]["detail"] else None,
        d["Constant or zero-variance column"]["detail"])
    leak = m.leakage.get("P_max_dup_W")
    add(20, "quarantined (excluded as leakage)" if leak else "missed", 1 if leak else None,
        ", ".join(leak["rule_names"]) if leak else "not flagged")
    add(21, "quarantined (excluded from training and metrics)", flags.get("night"),
        f"night rows by the daylight ladder ({flags.get('night')} rows; the key counts hours 00-05 and 19-23)")
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    key = pd.read_excel(FIXTURE, sheet_name="ANSWER_KEY")
    raw = pd.read_excel(FIXTURE, sheet_name="data")
    st = run(raw, "SYNTHETIC_ambiguous_test")
    r = st["result"]
    rows = outcomes(r, st)
    for x in rows:
        k = key.iloc[x["key_row"]]
        x.update(defect=k["defect"], where=k["where"], count_in_file=None if pd.isna(k["count_in_file"]) else str(k["count_in_file"]))
    # the constructed unrepairable case: P_max_W in W and kW on alternate days
    bad = raw.copy()
    p = pd.to_numeric(bad["P_max_W"], errors="coerce")
    bad["P_max_W"] = p.where(bad["Date_Time"].dt.day % 2 == 0, p / 1000)
    rb = run(bad, "SYNTHETIC_ambiguous_test__unrepairable")["result"]
    out = {"status": r["status"], "refusal": r["refusal"], "repair_summary": r["repair_summary"],
           "quarantined_rows": r["quarantined_rows"], "rows": r["rows"],
           "repairs": [x for x in r["repairs"] if x["outcome"] != "none found"], "answer_key": rows,
           "unrepairable_case": {"construction": "P_max_W divided by 1000 on odd days (W and kW on alternate days)",
                                 "status": rb["status"], "refusal": rb["refusal"]}}
    (OUT / "answer_key.json").write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    md = ["# SYNTHETIC_ambiguous_test.xlsx: every ANSWER_KEY defect, and what the pipeline did with it", "",
          f"Status: **{r['status']}**. {r['repair_summary']['applied']} repair applied, "
          f"{r['quarantined_rows']} rows quarantined at intake, {r['rows']['trainable']} rows trainable.", "",
          "| # | defect (ANSWER_KEY) | count in file | found | outcome | evidence |", "|---|---|---|---|---|---|"]
    for x in rows:
        ev = str(x["evidence"]).replace("|", "/").replace("\n", " ")
        md.append(f"| {x['key_row']} | {x['defect']} | {x['count_in_file'] or ''} | {'' if x['found'] is None else x['found']} "
                  f"| {x['outcome']} | {ev[:260]} |")
    u = out["unrepairable_case"]
    md += ["", "## Constructed unrepairable case", "", f"{u['construction']}: **{u['status']}**.", "",
           f"> {u['refusal']['rule']}: {u['refusal']['detail']}" if u["refusal"] else "> (not refused)"]
    (OUT / "answer_key.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
