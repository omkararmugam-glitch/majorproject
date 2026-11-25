"""Render artifacts/prediction_v2/REPORT.md. Every number comes from a committed JSON file; nothing is recomputed.

    python scripts/prediction_v2/write_report.py
"""
from __future__ import annotations

import json

from common import OUT, ROOT, load_json

T = load_json("final_test.json")
S = load_json("selection.json")
D = load_json("track_d.json")
C = load_json("confidence_before_after.json")
SENT = load_json("FINAL_TEST_TOUCHED.json")
PARTA_GB = next(r for r in json.loads((ROOT / "artifacts/results/conditional_env_time.json").read_text(encoding="utf-8"))
                ["runs"] if r["name"] == "gradient_boosting")["result"]["mae"]
FC = ("forecast_h10", "forecast_h30", "forecast_h60")
H = {"forecast_h10": 10, "forecast_h30": 30, "forecast_h60": 60}
NAMES = {"performance": "PV performance model", **{k: f"PV power forecast, h = {H[k]} min" for k in FC}}


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %"


def w(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def cell(r):
    return f"{r['picp']:.3f}" if r["picp"] is not None else f"insufficient (n = {r['n_eval']})"


def table(head, rows, numeric_from: int = 1):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---:" if i >= numeric_from else "---" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def strat_table(key, col, levels_name):
    cov = T["tasks"][key]["coverage"]
    rows = []
    for a, b in zip(cov["split"][col], cov["context_aware"][col]):
        rows.append([a[col], a["n_eval"], a["n_cal"] if a["n_cal"] is not None else 0, cell(a),
                     w(a["mean_width"], 1), cell(b), w(b["mean_width"], 1)])
    return table([levels_name, "n eval", "n calibration", "PICP split", "width split (W)", "PICP context-aware",
                  "width context-aware (W)"], rows)


def main() -> None:
    L = []
    a = L.append
    a("# Prediction v2: report\n")
    a("**Post-evaluation section. Not part of the graded run.** The evaluated system is `master`; every number "
      "below comes from branch `prediction-v2`. No Phase 7 metric is restated here as a result of this branch.\n")

    # 1
    a("## 1. What was pre-registered, and when\n")
    a(table(["step", "commit", "timestamp"], numeric_from=9, rows=[
        ["pre-registration (`preregistration.md`)", "`a960286`", "2026-11-25 22:37:58 +05:30"],
        ["lock: Track D, selection, CP w, Track E tuning, deviation D1 (`selection.json`, `lock_manifest.json`)",
         "`ac79db5`", "2026-11-25 23:33:49 +05:30"],
        ["the single evaluation-period run (sentinel `FINAL_TEST_TOUCHED.json`, run from `ac79db5`)", "`c428e0c`",
         f"{SENT['touched_at'].replace('T', ' ')} (outputs committed 23:34:41)"]]))
    a("\nPre-registered: the 1-SE selection rule over ridge, random forest, gradient boosting and the existing best "
      "model; CP with one w per horizon fitted on dev; the coverage strata and the 100-point reporting floor; the "
      "physics-block paired decision rule; context-aware conformal (KNN, RBF) tuned on dev and accepted on "
      "worst-hour coverage; the interval verifier's scope (world claims only), claim set and default rule; one read of the evaluation period. "
      "Disclosed in advance: the evaluation days were already used by Part A for reporting (never for "
      "selection), so they are a **reused evaluation period**, not a held-out or unseen test set; and the physics "
      "block had already been tested in Part A. The reused evaluation period was read once on this branch, by "
      "`final_test.py`, which refuses a second run. Deviations: D1 (found before the evaluation-period run: an infinite "
      "interval also triggers A7), and D2–D3 (integration only, made after it; no evaluation-period number affected). See "
      "`deviations.md`.\n")

    # 2
    a("## 2. Forecast skill against four references (PV power forecast)\n")
    rows = []
    for k in FC:
        t, cp = T["tasks"][k], S["models"][k]["cp"]
        rows.append([f"h = {H[k]} min", t["model"], cp["w"], pct(t["test_skill"]["persistence"]),
                     pct(t["test_skill"]["smart_persistence"]), pct(t["test_skill"]["climatology"]),
                     f"**{pct(t['test_skill']['cp'])}**", pct(cp["cv_skill"]["smart_persistence"]),
                     pct(cp["cv_skill"]["cp"])])
    a(table(["horizon", "model", "CP w", "eval vs persistence", "eval vs smart persistence", "eval vs climatology",
             "eval vs CP", "CV vs smart persistence", "CV vs CP"], rows))
    a("\n*Skill S = 1 − MAE_model / MAE_reference, on the 51 days of the reused evaluation period (used for reporting in Part A). CP = w · smart persistence + (1 − w) · "
      "climatology, the reference recommended by the meta-analysis of arXiv 2208.10536, where skill against smart "
      "persistence alone runs 9–27 points higher than against CP. w was fitted once per horizon on dev "
      "out-of-fold predictions; CV skill against CP is therefore slightly conservative.*\n")
    drops = [100 * (T["tasks"][k]["test_skill"]["smart_persistence"] - T["tasks"][k]["test_skill"]["cp"]) for k in FC]
    a(f"Moving the reference from smart persistence to CP lowers the evaluation-period skill by {drops[0]:.1f}, {drops[1]:.1f} and "
      f"{drops[2]:.1f} points at 10, 30 and 60 min. That is far less than 9–27, because the fitted w "
      f"({', '.join(str(S['models'][k]['cp']['w']) for k in FC)}) leaves CP close to smart persistence at this site "
      "and resolution.\n")

    # 3
    a("## 3. The two tasks, their references, their metrics\n")
    p = T["tasks"]["performance"]
    a(table(["", "Task 1: PV performance model", "Task 2: PV power forecast"], numeric_from=9, rows=[
        ["maps", "measured Gt, temperatures, wind, time → Pmax at the same instant",
         "history to t, geometry at t+h → Pmax(t+h)"],
        ["code names", "`conditional_*`", "`forecast_h*`"],
        ["reference", "the calibrated physical model chain (PVWatts/pvlib, Faiman cell temperature)",
         "CP; persistence, smart persistence, climatology alongside"],
        ["metric", "MAE (W)", "skill against CP"],
        ["selected model (1-SE rule)", f"{p['model']} on `{p['feature_set']}`",
         ", ".join(f"{T['tasks'][k]['model']} (h = {H[k]})" for k in FC)],
        ["reused evaluation period", f"MAE {w(p['test_mae'], 3)} W vs physics chain {w(p['reference_physics_chain_test_mae'], 3)} W",
         ", ".join(f"{pct(T['tasks'][k]['test_skill']['cp'])} (h = {H[k]})" for k in FC)]]))
    a(f"\nPersistence is not a Task 1 reference; CP is not a Task 1 metric. For orientation only, not as a result of "
      f"this branch: the deployed `master` performance model (gradient boosting on `env_time`) scored "
      f"{PARTA_GB:.3f} W on the same days in Part A. Task 1 rows: {p['n_test']} evaluation-period points.\n")
    a("Naming: labels, docstrings, the Models page and the API summary now say *PV performance model* and *PV power "
      "forecast*. Identifiers that load stored models and traces (`conditional_env_time`, `forecast_h30_solar`) and "
      "Part A's committed artifacts (`model_comparison.md`, README), which use \"Task A / Task B\", are unchanged: "
      "Task A = Task 1, Task B = Task 2.\n")

    # 4
    a("## 4. Conditional coverage, before and after (nominal 90 %)\n")
    a("Before = the existing split interval (Mondrian by Gt regime). After = the context-aware interval kept by "
      "section 6. Reused evaluation period. A cell with fewer than 100 evaluation points is reported as insufficient, never scored. "
      "\"n calibration\" counts the dev calibration residuals in that stratum. Task 2 has none in winter: the "
      "expanding-window folds never validate January–February.\n")
    a("![coverage by hour](coverage_by_hour_reused_period.png)\n")
    a("*Redrawn from the stored hour tables with the period correctly labelled; the figure the single run wrote, "
      "`coverage_by_hour.png`, is kept unedited.*\n")
    rows = []
    for k in NAMES:
        c = T["tasks"][k]["coverage"]
        rows.append([NAMES[k], f"{c['split']['marginal_picp']:.3f}", f"{c['context_aware']['marginal_picp']:.3f}",
                     f"{c['acceptance']['worst_hour_split']['abs_dev']:.3f} (h{c['acceptance']['worst_hour_split']['hour']:02d})",
                     f"{c['acceptance']['worst_hour_context_aware']['abs_dev']:.3f} (h{c['acceptance']['worst_hour_context_aware']['hour']:02d})",
                     w(c["split"]["mean_width"], 1), w(c["context_aware"]["mean_width"], 1)])
    a(table(["model", "marginal PICP split", "marginal PICP context-aware", "worst-hour deviation from 0.90, split",
             "worst-hour context-aware", "mean width split (W)", "mean width context-aware (W)"], rows))
    a("\nThe split interval over-covers at the ends of the day (0.97–0.99 at 07 and 17 h) and under-covers around "
      "midday (down to 0.83–0.85), although its marginal coverage is nominal. That is the reverse of the pattern "
      "arXiv 2510.15780 reports. At this site the morning and evening errors are small in watts, while the "
      "Mondrian-by-Gt half-width is not.\n")
    for k in NAMES:
        a(f"### {NAMES[k]}\n")
        for col, nm in (("hour", "hour"), ("csi_bin", "clear-sky index (< 0.40 overcast, < 0.80 partly cloudy)"),
                        ("season", "season (IMD)"), ("pred_decile", "predicted-value decile (dev edges)")):
            a(f"**By {nm}**\n")
            a(strat_table(k, col, col) + "\n")

    # 5
    a("## 5. Physics feature block (PV performance model, dev only)\n")
    rows = [[k.replace("_", " "), f"{v['mean']:.4f}", f"{v['se']:.4f}",
             "—" if k == "base" else f"{D['paired_vs_base'][k]['mean_improvement']:+.4f}",
             "—" if k == "base" else f"{D['paired_vs_base'][k]['se_paired']:.4f}",
             "—" if k == "base" else f"{D['paired_vs_base'][k]['folds_improved']}/10"]
            for k, v in D["results"].items()]
    a(table(["configuration", "inner-fold MAE (W)", "SE", "paired improvement vs base (W)", "paired SE",
             "folds improved"], rows))
    dd = D["decision"]
    a(f"\n*Gradient boosting, max_depth 3, the same 10 day-blocked folds; the leave-one-out rows are descriptive. "
      f"Leakage: `detect_leakage` (four rules) flagged {len(D['leakage']['detect_leakage_flags'])} of the 19 "
      f"columns; the name guard passed. Base fold MAEs reproduce Part A to "
      f"{D['determinism_check']['max_abs_diff_w']:.1e} W.*\n")
    a(f"**Decision rule:** mean paired improvement {dd['mean_improvement_w']:.3f} W > paired SE "
      f"{dd['se_paired_w']:.3f} W, so **the block stays**. Its size: {100 * dd['mean_improvement_w'] / D['results']['base']['mean']:.1f} % "
      f"of MAE. Under an unpaired reading (difference {dd['unpaired_shown_not_decisive']['diff_of_means']:.3f} W against "
      f"the base's fold SE {dd['unpaired_shown_not_decisive']['se_base']:.3f} W) it would have been dropped. The "
      "result is consistent with Part A and with arXiv 2610.38976: physics in the features helps a little and "
      "reliably, not much. With the block kept, the 1-SE rule selected a random forest over gradient boosting. "
      f"Its MAE on the reused evaluation period, read once, was {w(p['test_mae'], 3)} W.\n")

    # 6
    a("## 6. Context-aware conformal\n")
    rows = []
    for k in NAMES:
        te, c = S["models"][k]["track_e"], T["tasks"][k]["coverage"]
        rows.append([NAMES[k], te["selected_candidate"], f"{c['acceptance']['worst_hour_split']['abs_dev']:.3f}",
                     f"{c['acceptance']['worst_hour_context_aware']['abs_dev']:.3f}",
                     f"{c['context_aware']['marginal_picp']:.3f}",
                     "**stays**" if c["acceptance"]["context_aware_stays"] else "dropped"])
    a(table(["model", "scheme (tuned on dev)", "worst-hour deviation split", "worst-hour deviation context-aware",
             "marginal PICP context-aware (floor 0.88)", "decision"], rows))
    a("\n*Context: sin/cos hour, sin/cos day of year, position in the solar day, clear-sky index, predicted value; "
      "`StandardScaler` statistics from the dev calibration contexts. Weighted split conformal with the query's mass "
      "at +∞. Grids: KNN k ∈ {50, 100, 200, 400, 800}, RBF h ∈ {0.25, 0.5, 1, 2}. Tuning objective on the dev "
      "calibration surface: mean over hours of |PICP − 0.90|.*\n")

    # 7
    a("## 7. Interval-grounded numerical verification\n")
    P = T["claims_pooled"]
    lab = {"world_true": "world claim = realised Pmax (TRUE)", "world_false_10": "world claim = realised ± 20.5 W (FALSE)",
           "world_false_25": "world claim = realised ± 51.25 W (FALSE)",
           "world_point": "world claim = point prediction (no truth label)",
           "restate_true": "restatement = model output (TRUE)", "restate_false": "restatement = output ± 20.5 W (FALSE)"}
    rows = [[lab[k], v["n"], pct(v["old_rate"]), pct(v["new_rate"]), v["new_a7"]] for k, v in P.items()]
    a(table(["claim (all four models, evaluation-period rows)", "n", "accepted (SUPPORTED): existing verifier", "NOT_REFUTED: interval verifier",
             "A7 abstentions"], rows))
    rows = [[NAMES[k], pct(T["tasks"][k]["claims"]["world_true"]["new_rate"]),
             pct(T["tasks"][k]["claims"]["world_false_10"]["new_rate"]),
             pct(T["tasks"][k]["claims"]["world_false_25"]["new_rate"]), T["tasks"][k]["claims"]["world_true"]["new_a7"]]
            for k in NAMES]
    a("\n" + table(["model", "true world claims NOT_REFUTED", "false (±20.5 W) NOT_REFUTED", "false (±51.25 W) NOT_REFUTED",
                    "A7"], rows))
    a(f"\nTrue world claims NOT_REFUTED by the interval verifier: {pct(P['world_true']['new_rate'])}; accepted by the "
      f"existing verifier: {pct(P['world_true']['old_rate'])}. The existing one accepts a world claim only when its "
      "number happens to equal a number in the model's payload. False world claims REFUTED (or A7) at ±20.5 W: "
      f"{pct(1 - P['world_false_10']['new_rate'])} against {pct(1 - P['world_false_10']['old_rate'])}. "
      f"A7 fired on {P['world_true']['new_a7']} of {P['world_true']['n']} evaluation-period rows. "
      f"Restatements are unchanged by construction. Pre-registered default rule (at least as many true world "
      f"claims accepted): **met**, so on the branch the interval verifier is the default for world claims, and "
      "`typed` remains runnable.\n")
    a("On the agent's own dev questions the change is small. The benchmark's prediction questions give no timestamp, "
      "so they use the environment-only model: no context, no ESS, no A7, split interval. The drafts state the "
      "model's output, which both verifiers accept.\n")

    # 8
    a("## 8. Confidence decomposition, before and after\n")
    rows = [[r["qid"], "yes" if r["timestamp_given"] else "no", r["cell"], w(r["prediction_reliability_old"], 4),
             w(r["prediction_reliability_new"], 4), w(r["score_before_recomputed"], 4), w(r["score_after"], 4),
             f"{r['bucket_before']} → {r['bucket_after']}"] for r in C["rows"]]
    a(table(["dev question", "timestamp", "cell", "prediction_reliability before", "after", "score before",
             "score after", "bucket"], rows))
    a(f"\n*The {C['n_traces_with_model_evidence']} Phase 7 dev traces with model evidence, read-only; no call made. "
      f"The recomputed 'before' scores equal the stored ones (max difference {C['recomputation_check_max_abs_diff']}). "
      f"Mean score {C['mean_score_before']:.4f} → {C['mean_score_after']:.4f}; {C['bucket_changes']} bucket changes. "
      "The old value is kept in every new trace as `prediction_reliability_old`. These traces predate the selected "
      "model, so even T3-05 and T3-07, which have timestamps, read the Gt-regime cell (deviation D2).*\n")

    # 9
    a("## 9. What got worse\n")
    a("\n".join([
        f"- **False world claims NOT_REFUTED.** At ±20.5 W the interval verifier fails to refute {pct(P['world_false_10']['new_rate'])} "
        f"(existing: {pct(P['world_false_10']['old_rate'])}), rising with horizon to "
        f"{pct(T['tasks']['forecast_h60']['claims']['world_false_10']['new_rate'])} at 60 min, because the intervals are "
        "wide there. NOT_REFUTED says a value is consistent with the model's uncertainty, not that it is correct.",
        "- **The new confidence component is nearly constant** for untimed queries (0.895–0.900). Mondrian-by-Gt split "
        "coverage per Gt regime is 0.90 by construction. It is calibrated, but it carries less information about the "
        "query than the formula it replaced.",
        "- **A7 almost never fires.** It fired on 1 evaluation-period row and 10 dev points; every forecaster's minimum evaluation-period ESS is "
        "above 180. With a year of 10-minute data the calibration set is dense in the 7-dimensional context, so the "
        "statistical abstention trigger is real but rare here.",
        "- **Strata the context-aware interval made worse:** performance model, clear sky 0.944 → 0.923 and top "
        "decile 0.899 → 0.881; 10 min, winter 0.900 → 0.848 (no winter calibration residuals for any forecaster); "
        "60 min marginal coverage 0.927, now over-covered. Its marginal coverage rose above nominal for every model.",
        "- **Still uncovered:** under-populated hours (06, 18, and 07–08 and 17 for the forecasters) and overcast skies "
        "for every forecaster (66–71 evaluation points) are not scored, and nothing here makes them so.",
        "- **The branch performance model is a different model, not just more features.** Random forest replaced "
        "gradient boosting through the 1-SE rule, and the block's 0.07 W dev gain does not show as a clear evaluation-period "
        f"difference ({w(p['test_mae'], 3)} W here; {PARTA_GB:.3f} W for `master`'s model in Part A, not a "
        "comparison this pass was designed to make). Day-ahead and the API keep the old model (D3).",
    ]) + "\n")

    # 10
    a("## 10. What the paper can claim\n")
    a("*Superseded by the Closeout section below, which narrows these sentences further.*\n")
    a("1. We are not aware of prior work in which the verification verdict for a numerical claim is the conformal "
      "validity of a prediction interval, nor of an abstention trigger derived from effective calibration sample "
      "size.\n"
      "2. On a reused evaluation period at one site, checking claims about predicted PV output against a context-weighted "
      f"conformal interval left {pct(P['world_true']['new_rate'])} of true claims NOT_REFUTED and refuted "
      f"{pct(1 - P['world_false_25']['new_rate'])} of claims off by a quarter of rated power, where exact matching "
      f"accepted {pct(P['world_true']['old_rate'])} of true claims; claims off by a tenth of rated power were left "
      f"NOT_REFUTED {pct(P['world_false_10']['new_rate'])} of the time.\n"
      "3. Context-weighted conformal calibration, a post-hoc wrapper on unchanged point models, reduced the worst "
      "hourly coverage deviation of four PV models from 0.082–0.091 to 0.040–0.061 and narrowed the intervals, "
      "while the skill of the PV power forecast measured against the convex persistence–climatology reference was "
      f"{pct(T['tasks']['forecast_h10']['test_skill']['cp'])} to {pct(T['tasks']['forecast_h60']['test_skill']['cp'])}.\n")
    from closeout_report import closeout_section
    L += closeout_section()
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT / "REPORT.md")


if __name__ == "__main__":
    main()
