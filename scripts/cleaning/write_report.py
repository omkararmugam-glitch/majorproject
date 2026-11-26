"""Render artifacts/cleaning/REPORT.md from the committed JSON (equivalence, rules, audit).

    python scripts/cleaning/write_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "artifacts" / "cleaning"


def table(head, rows, numeric_from=1):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---:" if i >= numeric_from else "---" for i in range(len(head))) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main() -> None:
    B = json.loads((OUT / "equivalence_baseline.json").read_text(encoding="utf-8"))
    A = json.loads((OUT / "equivalence_after_move.json").read_text(encoding="utf-8"))
    R = json.loads((OUT / "rules_v1.json").read_text(encoding="utf-8"))
    U = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    S = U["sources"]
    L = []
    a = L.append
    a("# The cleaning layer: report\n")
    a("Branch `cleaning-layer`, cut from `prediction-v2` after the closeout (`22579ab`). `master` is untouched. "
      "Post-evaluation work, not part of the graded run. Nothing is written to `artifacts/evaluation/`.\n")

    a("## 1. The equivalence test\n")
    a(table(["", "file SHA-256", "content SHA-256 (columns, dtypes, every value)"], [
        ["committed `data/processed/clean_dataset.parquet`", f"`{B['committed_file_sha256'][:16]}…`",
         f"`{B['committed_content_sha256'][:16]}…`"],
        ["before the move: old `src/clean.py` rerun from the raw workbook", f"`{B['old_code_rerun_file_sha256'][:16]}…`",
         f"`{B['old_code_rerun_content_sha256'][:16]}…`"],
        ["after the move: `src/cleaning/record.py` rerun from the raw workbook", f"`{A['layer_file_sha256'][:16]}…`",
         f"`{A['layer_content_sha256'][:16]}…`"]], numeric_from=9))
    a(f"\nAll three are identical, byte for byte and value for value ({A['rows']:,} rows × {A['columns']} columns). "
      "The run reads `data/raw/Solar PV HIT-data.xlsx`, not the interim cache. Full hashes are in "
      "`equivalence_baseline.json` and `equivalence_after_move.json`, and `tests/test_cleaning_layer.py` reruns the "
      "check. The earlier MD5 test (`test_schema.py`) also passes; the read-time provenance column is dropped "
      "before it hashes.\n")
    a("**2011 `hit_rw`: not done, because it does not exist.** There is no 2011 record and no `hit_rw` path anywhere "
      "in the tree: not in code, scripts, tests or `data/raw/`, which holds only the 2010 workbook. There is nothing "
      "to hash.\n")

    a("## 2. One implementation\n")
    a("The rules were **moved**, not rewritten, with `git mv src/clean.py src/cleaning/record.py`. Because "
      "`src/clean.py` was then recreated as an alias, a plain commit diff shows `record.py` as a new file. Compared "
      "file to file (`git diff prediction-v2:src/clean.py cleaning-layer:src/cleaning/record.py`), the move changed "
      "7 lines and no rule. They add the PREDICTED check at the top of `clean()` and the MEASURED tag in "
      "`load_clean()`. `src/clean.py` is now a few lines that make it the same module object as "
      "`src.cleaning.record`; it contains no function. Everything else in the layer is new: `provenance.py`, `rules.py`, `stage.py`, "
      "`equivalence.py`.\n")
    a("Every path now reaches cleaning through the layer:\n"
      "- **the 2010 record and uploaded plant files:** `src.cleaning.record.clean` (`run_pipeline`, the Data page, "
      "site training);\n"
      "- **every gridded weather series** (day-ahead, day profile, site estimation, Tier 2, site inference): "
      "`ReanalysisProvider` / `ForecastProvider.get` call `clean_raw` (steps 1–4 of `src.cleaning.stage`) before "
      "transposition and cell temperature, which are step 5;\n"
      "- **what-if inputs and short-horizon history:** a cleaning record per prediction (`point_record`).\n")
    a("**A search for a second implementation** (flagging, dedupe, interpolation, fill and clip calls outside "
      "`src/cleaning/`) finds none. What it does find, and why each is not a cleaning path, so you can judge:\n"
      "- `np.clip` on model **outputs**, to the power bounds (`predict.py`, `tier2.py`);\n"
      "- the clear-sky index clip in **derivation**, step 5 (`solar.py`, `features.py`);\n"
      "- the ERA5 **bias corrections** in `tier2.py` and `site_estimate.py`, which adjust values rather than exclude "
      "rows;\n"
      "- the A1 physical-consistency check on a **requested** what-if input (`predict.physical_inconsistencies`). "
      "That is the model's domain gate, not data cleaning, and it is recorded in the cleaning record as "
      "\"physically_inconsistent (requested input: A1)\".\n")
    a("**No cleaning rule references a model output.** A test scans `src/cleaning/` for model loading, prediction "
      "calls, out-of-fold residuals or `src.predict` / `src.models` imports. The ratio rule is the existing "
      "binned-median lookup of power over irradiance against temperature, a data statistic and not a model.\n")

    t = R["clear_sky_tolerance"]
    a("## 3. The clear-sky tolerance\n")
    a(f"**{t['value']}**, frozen in `artifacts/cleaning/rules_v1.json`: {t['derivation']}. That's {t['n_rows']:,} "
      f"rows; median index {t['median']}, maximum observed {t['max_observed']}. Derived once by "
      "`src.cleaning.rules.derive_v1`, which refuses to overwrite an existing version, and loaded thereafter. Above "
      "it a row is **flagged and kept**: cloud-edge enhancement is real, so nothing is capped. The tolerance was "
      "derived on plane-of-array irradiance and is applied to the clear-sky index of GHI as well; that transfer is "
      "an assumption. At Delhi the band between the tolerance and the top-of-atmosphere bound is narrow (one test "
      "hour: clear-sky 873, tolerance 1,146, extraterrestrial 1,193 W/m²).\n")

    a("## 4. Quarantine counts by reason, every source\n")
    rows = [["the 2010 record (626 flagged rows)", k, v] for k, v in S["measured_2010_record"]["quarantined_by_reason"].items()]
    re = S["reanalysis"]
    rows.append(["ERA5 reanalysis, hit_2010, 2010 (8,760 hour means)", "any rule", re["hours_quarantined_total"]])
    fc = S["forecast"]
    rows.append([f"Open-Meteo forecast ({len(fc)} cached runs, {sum(f['hours_requested'] for f in fc)} hours)",
                 "any rule", sum(f["hours_quarantined_total"] for f in fc)])
    for s in S["satellite"]:
        for k, v in (s["quarantined"] or {"any rule": 0}).items():
            rows.append([s["name"], k, v])
    a(table(["source", "reason", "rows"], rows, numeric_from=2))
    a("\nThe 2010 record's flagged rows were backfilled into the `quarantine` table (`data/activity.db`; "
      f"{sum(q['n'] for q in U['quarantine_store'])} rows, rule version `record_2010`). The table has triggers that "
      "refuse every DELETE and UPDATE. Weather quarantine rows from the stage are written to the same table when "
      "the app logs a prediction. The cached reanalysis and forecast series hit no physical rule; the layer's "
      "quarantine path is exercised only by constructed cases in the tests.\n")

    a("## 5. Imputation, by source and method\n")
    a(table(["source", "rows imputed", "method"], [
        ["ERA5 reanalysis 2010", re["hours_imputed"], R["gaps"]["method"]],
        ["Open-Meteo forecast (all cached runs)", sum(f["hours_imputed"] for f in fc), R["gaps"]["method"]],
        *[[s["name"], s["imputed"], "never (satellite gaps are not imputed)"] for s in S["satellite"]],
        ["the 2010 record", 0, "none: null targets stay null (existing rule)"]], numeric_from=1))
    a(f"\nNo weather gap-fill existed before this layer. The method is new, recorded in the rule set (one missing "
      f"step at most; longer gaps stay missing) and marks rows `IMPUTED`. {R['gaps']['note']}. Quarantined hours are "
      "never imputed over.\n")

    a("## 6. The night gate\n")
    a(table(["source", "rows kept", "night rows kept", "rows excluded from metrics", "rows in metrics"], [
        ["ERA5 reanalysis 2010", re["hours_clean"], re["night_rows_kept"], re["rows_excluded_from_metrics"], re["rows_in_metrics"]],
        ["forecast (all cached runs)", sum(f["hours_clean"] for f in fc), sum(f["night_rows_kept"] for f in fc),
         sum(f["rows_excluded_from_metrics"] for f in fc), sum(f["rows_in_metrics"] for f in fc)],
        *[[s["name"], s["rows_clean"], s["night_rows_kept"], s["rows_excluded_from_metrics"], "—"] for s in S["satellite"]],
        ["the 2010 record", S["measured_2010_record"]["rows"], 0, 0, S["measured_2010_record"]["rows"]]]))
    a(f"\nNight rows (solar elevation ≤ 0) are genuine zeros: kept in every series, and `in_metrics` is false. The "
      f"domain in force is data-derived: irradiance ≥ **{R['domain']['irradiance_min_w_m2']} W/m²**, the minimum Gt "
      "over the 2010 record's trainable rows. It is applied to plane-of-array irradiance after derivation, together "
      "with the night gate (`stage.metric_mask`), and set explicitly in the rule set rather than inherited from the "
      "old dataset's shape. The day-profile energy total now counts an hour only if it passes that gate. The 2010 "
      "record itself has no night rows: it was already Gt ≥ 100.\n")

    a8 = R["a8"]
    a("## 7. A8\n")
    a(f"**Threshold:** a prediction is refused with `A8_INPUT_DATA_REJECTED` if its target hour did not survive "
      f"cleaning (quarantined, or missing and not imputable), or if more than "
      f"**{a8['max_quarantined_fraction_of_window']:.0%}** of its window's hours were quarantined. Both are in "
      "`rules_v1.json`.\n")
    tested = re.get("a8_target_hours_tested", 0) + sum(f.get("a8_target_hours_tested", 0) for f in fc)
    fired = re.get("a8_target_hours_fired", 0) + sum(f.get("a8_target_hours_fired", 0) for f in fc)
    a(f"**How often it fired:** {fired} of {tested:,} daylight target hours across the 2010 reanalysis year and the "
      "cached forecast runs. The real sources were clean, so it was demonstrated only by the constructed cases in "
      "`tests/test_cleaning_layer.py`: a quarantined target hour, an unfillable gap, and a window more than 25 % "
      "quarantined. One of those runs day-ahead end to end and gets back `fallback_reason = input_data_rejected` "
      "with no number.\n")
    a("A8 is its own code, not an A1 sub-reason, so the reason-code table now has eight entries. It appears in "
      "`src/abstain.py` (checked before A1 and routed as `cleaning_layer`), the abstention card title, the "
      "prediction card's no-prediction text and `/limitations` (`input_data_rejected`). Reaching it through the "
      "agent needs a tool that returns a cleaning rejection. The agent's tools are the what-if and the "
      "short-horizon forecaster, whose inputs are a supplied value (A1 when impossible) and the cleaned record, so "
      "in the agent A8 is wired but unreachable today. It is reachable through day-ahead, the day profile and the "
      "API.\n")

    a("## 8. The provenance audit\n")
    rows = []
    for store, c in U["provenance"].items():
        if store == "activity store":
            for tname, cc in c.items():
                rows.append([f"activity store: {tname}", ", ".join(f"{k} {v:,}" for k, v in cc.items()) or "empty"])
        else:
            rows.append([store, ", ".join(f"{k} {v:,}" for k, v in c.items())])
    for s in ("reanalysis",):
        rows.append([f"stage output: {S[s]['name']}", ", ".join(f"{k} {v:,}" for k, v in S[s]["provenance"].items())])
    rows.append(["stage output: forecast runs", f"FORECAST {sum(f['provenance'].get('FORECAST', 0) for f in fc):,}"])
    a(table(["store", "rows by origin"], rows, numeric_from=9))
    a("\nProvenance values: MEASURED, REANALYSIS, FORECAST, SATELLITE, IMPUTED, PREDICTED (`src.cleaning.provenance`). "
      "Where each one lives:\n"
      "- **the committed parquet:** cannot gain a column without breaking the equivalence hash, so `load_clean` tags "
      "its rows MEASURED on read;\n"
      "- **stage output:** every row carries its own origin;\n"
      "- **the app store:** `predictions` and `queries` carry PREDICTED, and `quarantine` carries the excluded row's "
      "origin. An existing database is migrated in place (columns added), never recreated.\n")
    a("Not tagged, because their rows are not measurements: `ingestions` (document metadata), `errors` (system "
      "failures), the chunk store and the LLM cache.\n")
    a("**The training-path test passes.** `build_conditional_matrix` and `build_forecast_matrix`, which every "
      "training path goes through, accept MEASURED rows only and refuse loudly otherwise:\n"
      "- a single PREDICTED row is refused;\n"
      "- FORECAST, REANALYSIS and IMPUTED rows are refused;\n"
      "- a frame with no provenance at all is refused;\n"
      "- `clean()` refuses PREDICTED rows before fitting its ratio statistics;\n"
      "- the existing model gap-fill (`reconstructed_pmax.csv`, PREDICTED) is refused at both gates.\n\n"
      "The column-level leakage detector would pass all of these cases: they are row-provenance failures.\n")

    a("## 9. What got worse\n")
    a("\n".join([
        "- **Behaviour changed for every gridded weather path.** Day-ahead, the day profile, site estimation, Tier 2 "
        "and site inference now see cleaned series: dropped quarantined hours, imputed single gaps, the energy gate. "
        "On the cached data nothing changed, but Part A's Tier 2 and site-inference numbers were produced before "
        "the layer and were not rerun.",
        "- **A bug found and fixed in this pass.** The first version compared hour-mean GHI with the "
        "extraterrestrial value at the interval midpoint. That quarantined 200 genuine sunrise hours of an ERA5 "
        "typical year. The bound now uses the hour-mean extraterrestrial irradiance, and a test fixes it.",
        "- **A new confidence component, `input_data`** (weight 0.05, share of inputs that survived cleaning), "
        "re-weights every confidence score that has model evidence by a small amount.",
        "- **`PredictionResult` gained one appended optional field, `cleaning`.** The contract test was updated.",
        "- **A8 is unreachable in the agent today** (see 7).",
        "- **The 2011 equivalence test cannot be run**: there is no 2011 data.",
        "- **The clear-sky tolerance transfers a POA-derived value to GHI**, which is an assumption.",
        "- **The live-sites branch was built before this layer.** It must be rebased onto it, and its replay and live "
        "paths switched to these functions, before it can merge.",
    ]) + "\n")
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT / "REPORT.md")


if __name__ == "__main__":
    main()
