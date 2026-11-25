"""The Closeout section of REPORT.md and its figures. Every number comes from a committed JSON file.

Called by write_report.py. Figures are redrawn from stored aggregates (final_test.json hour tables,
closeout_dev.json, closeout_lc.json); no prediction is made and nothing from the evaluation period is read.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from common import OUT, ROOT, load_json

NAMES = {"performance": "PV performance model", "forecast_h10": "PV power forecast, h = 10 min",
         "forecast_h30": "PV power forecast, h = 30 min", "forecast_h60": "PV power forecast, h = 60 min"}
NOMINAL = 0.90
INK, MUTED, GRID = "#2B2F36", "#6B7280", "#D9DCE1"
SERIES = ("#2F6FB0", "#D9822B", "#3A9D6A", "#8E5BB5")


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %"


def table(head, rows, numeric_from=1):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---:" if i >= numeric_from else "---" for i in range(len(head))) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)


def fig_coverage(T) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (k, name) in zip(axes, NAMES.items()):
        c = T["tasks"][k]["coverage"]
        ax.axhline(NOMINAL, color=MUTED, lw=1, ls="--")
        for col, lab, colour in (("split", "split (Mondrian by Gt)", SERIES[0]), ("context_aware", "context-aware", SERIES[1])):
            rows = [r for r in c[col]["hour"] if r["picp"] is not None]
            ax.plot([r["hour"] for r in rows], [r["picp"] for r in rows], marker="o", ms=3.5, lw=1.6, color=colour, label=lab)
        for r in c["split"]["hour"]:
            ax.annotate(str(r["n_eval"]), (r["hour"], 0.615), ha="center", fontsize=6, color=MUTED)
            if r["picp"] is None:
                ax.annotate("×", (r["hour"], 0.655), ha="center", fontsize=8, color=MUTED)
        ax.set_title(name, fontsize=8, color=INK)
        ax.set_xticks(range(6, 19, 2))
        ax.set_ylim(0.6, 1.02)
        ax.set_xlabel("hour (local standard time)", fontsize=7, color=MUTED)
        _axes(ax)
    axes[0].set_ylabel("PICP, reused evaluation period", fontsize=7, color=MUTED)
    axes[0].legend(fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.text(0.5, 0.005, "Nominal 90 % dashed. Numbers: evaluation points per hour; × = fewer than 100, not scored.",
             ha="center", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    name = "coverage_by_hour_reused_period.png"
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    return name


def fig_alpha(D) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, fk, title in ((axes[0], "false_10", "false claims off by 0.10 × rated (20.5 W)"),
                          (axes[1], "false_25", "false claims off by 0.25 × rated (51.25 W)")):
        for colour, (k, name) in zip(SERIES, NAMES.items()):
            sw = D["models"][k]["sweep"]
            x = [r[f"{fk}_not_refuted"] for r in sw]
            y = [r["true_not_refuted"] for r in sw]
            ax.plot(x, y, marker="o", ms=3.5, lw=1.6, color=colour, label=name)
            for r, xi, yi in zip(sw, x, y):
                if r["alpha"] in (0.30, 0.10, 0.01):
                    ax.annotate(f"α={r['alpha']:g}", (xi, yi), textcoords="offset points", xytext=(4, -9),
                                fontsize=6, color=colour)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("false-claim NOT_REFUTED rate", fontsize=7, color=MUTED)
        ax.set_xlim(-0.02, 1.0)
        _axes(ax)
    axes[0].set_ylabel("true-claim NOT_REFUTED rate", fontsize=7, color=MUTED)
    axes[0].legend(fontsize=6, frameon=False, loc="lower right")
    fig.text(0.5, 0.005, "Dev calibration surface; α ∈ {0.30, 0.20, 0.10, 0.05, 0.01}. At α = 0.01 A7 abstentions "
             "lower the true-claim rate.", ha="center", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    name = "alpha_sweep.png"
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    return name


def fig_lc(L) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vols = sorted(int(v) for v in L["by_volume"])
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    mean = [L["by_volume"][str(v)]["a7_rate_mean"] for v in vols]
    lo = [L["by_volume"][str(v)]["a7_rate_range"][0] for v in vols]
    hi = [L["by_volume"][str(v)]["a7_rate_range"][1] for v in vols]
    ax.fill_between(vols, lo, hi, color=SERIES[0], alpha=0.15, lw=0)
    ax.plot(vols, mean, marker="o", ms=4, lw=1.8, color=SERIES[0], label="A7 firing rate (mean; band = range of 4 starts)")
    ax.axhline(0.05, color=MUTED, lw=1, ls="--")
    ax.annotate("5 % (pre-registered crossover level)", (vols[-1], 0.05), textcoords="offset points", xytext=(-4, 4),
                ha="right", fontsize=6, color=MUTED)
    acc = L["accuracy_crossover_days_part_a"]
    ax.axvline(acc, color=SERIES[1], lw=1, ls=":")
    ax.annotate(f"accuracy crossover, Part A ({acc} d)", (acc, 0.9), textcoords="offset points", xytext=(4, 0),
                fontsize=6, color=SERIES[1])
    ax.set_xscale("log")
    ax.set_xticks(vols)
    ax.set_xticklabels([str(v) for v in vols])
    ax.set_xlabel("training volume (days of history)", fontsize=7, color=MUTED)
    ax.set_ylabel("share of queries abstained (A7)", fontsize=7, color=MUTED)
    ax.set_ylim(0, 1.02)
    _axes(ax)
    ax.legend(fontsize=6, frameon=False, loc="center left")
    fig.tight_layout()
    name = "a7_by_volume.png"
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    return name


def miscoverage_ratio(c, col="split"):
    rows = [r for r in c[col]["hour"] if r["picp"] is not None]
    mis = [1 - r["picp"] for r in rows]
    return max(mis) / min(mis) if min(mis) > 0 else float("inf"), min(mis), max(mis)


def closeout_section() -> list[str]:
    T, D, L = load_json("final_test.json"), load_json("closeout_dev.json"), load_json("closeout_lc.json")
    C = load_json("closeout_confidence.json")
    f_cov, f_alpha, f_lc = fig_coverage(T), fig_alpha(D), fig_lc(L)
    model_files = [CFG_MODEL for CFG_MODEL in (ROOT / "artifacts/models/hit_2010/conditional_env_time_physics.joblib",
                                               ROOT / "artifacts/models/hit_2010/conditional_env_time_physics.json")]
    manifest = {"note": "sha256 of git-ignored files after the closeout; lock_manifest.json is unchanged",
                "lock_manifest_still_matches": all(hashlib.sha256((OUT / k).read_bytes()).hexdigest() == v
                                                   for k, v in load_json("lock_manifest.json")["files"].items()),
                "files": {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in model_files + sorted(OUT.glob("*.parquet"))}}
    (OUT / "closeout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    S = []
    a = S.append
    a("\n---\n\n# Closeout\n")

    # 1
    a("## C1. Zero new reads of the evaluation period\n")
    a("No step of the closeout read the reused evaluation period. The α grid, the shipped-α rule and the protocols "
      "for the accepted-set and learning-curve analyses were committed in the pre-registration addendum **`7f00a1d`** "
      "(2026-11-26 00:52:32 +05:30) before any of them ran. The single run at `c428e0c` stored aggregates only, with "
      "no per-row predictions, residuals, ESS or A7 decisions. An α sweep \"against the stored claims\", or "
      "accepted-set coverage \"from the stored A7 decisions\", on that period would therefore have needed it "
      "re-predicted: a new read. Under the closeout's own rule those analyses were **not run** on it. They ran on "
      "the dev calibration surface and on dev-only learning-curve blocks instead. Choosing the shipped α there is "
      "also the correct protocol: choosing it on the evaluation period would be selection on it. Every script "
      "asserts that it received no evaluation row (`assert_not_touching_test`).\n")
    a("**Provenance, corrected.** `src/` on `master` was already not byte-identical to the Phase 7 run commit "
      "(`fe35867`) before this branch existed: `d9282fd` added `src/site_estimate.py`, and `bbbede5` changed it. "
      "Earlier wording that assumed byte-identity was wrong. The reused evaluation period is the 51 days Part A used "
      "for reporting. Throughout this report it is called the **reused evaluation period**, never a held-out, "
      "unseen or fresh test set.\n")

    # 2
    a("## C2. The interval verdict is NOT_REFUTED\n")
    a("**NOT_REFUTED means the claimed value lies inside a conditionally valid interval: the model cannot rule it "
      "out. It does not mean the claim is correct.** Formerly named VERIFIED. The three verdicts are NOT_REFUTED, "
      "REFUTED and A7_NO_VALID_INTERVAL. The typed verifier's deterministic exact match keeps its strong verdict "
      "(SUPPORTED, shown as \"supported\").\n")
    a("The rename flows through `src/verify/interval.py`, the trace (`Verdict.strength`, method "
      "`interval_not_refuted` / `interval_refuted` / `interval_a7`), the reason-code table (`src/abstain.py`), "
      "`/limitations` (`no_valid_interval`), the UI and this report. The agent graph is unchanged, so its internal "
      "routing category for a NOT_REFUTED claim is still SUPPORTED: the sentence is kept in the answer, and "
      "`verification_pass_rate` counts it as passing. Readers see `strength`. The UI renders it muted, italic and not "
      "bold (\"supported\" is bold and green), never in the error style, with one line beside it: *consistent with "
      "the model's prediction interval at 90 %; the model cannot distinguish claims closer than its own "
      "uncertainty.*\n")

    # 3
    a("## C3. Track C is a confirmation; Track E is continuous weighting against fixed strata\n")
    rows = []
    for k, name in NAMES.items():
        c = T["tasks"][k]["coverage"]
        rs, lo, hi = miscoverage_ratio(c, "split")
        rc, clo, chi = miscoverage_ratio(c, "context_aware")
        rows.append([name, f"{rs:.1f}×", f"{100 * lo:.1f}–{100 * hi:.1f} %", f"{rc:.1f}×", f"{100 * clo:.1f}–{100 * chi:.1f} %"])
    a(table(["model (reused evaluation period, hours with ≥ 100 points)", "max/min hourly miscoverage, split",
             "range, split", "max/min, context-aware", "range, context-aware"], rows))
    a("\n*Geometry-Conditioned Conformal Calibration for Guaranteed False-Alarm Control in Uncertain Nonlinear "
      "Photovoltaic Systems*, Applied Sciences 16(20):10156, reports that the false-alarm rate of pooled "
      "split-conformal calibration varies by a factor of **58.3** across solar-elevation strata (100.44 kWp near "
      "Madrid, 33 measured days, α = 0.05). It fixes this with Mondrian conformal over elevation strata (cuts at 29°, "
      "20°, 10°): per-stratum false-alarm rates 5.4–6.2 % and 5.7 % marginally, against 5 %. Our pooled-by-Gt split "
      "interval shows the same phenomenon, measured on power rather than on a fault score: hourly miscoverage varies "
      "by the factors above. **Track C is therefore an independent confirmation on different hardware, not a "
      "discovery.**\n")
    a("**Conformity score.** Ours is the **absolute** residual |y − ŷ|, not normalised (`src/models.py`, "
      "`conformal_quantiles`; the same score in `src/conformal_context.py`). With an absolute score, a stratum's "
      "half-width is set by its pooled error scale. Hours whose errors are smaller in watts than that scale "
      "(07 and 17 h, low output) are over-covered, and hours whose errors are larger (midday) are under-covered. The "
      "direction of miscoverage follows from the score's scaling. A normalised score would move it.\n")
    a("**Track E, repositioned.** The geometry-conditioned paper calibrates within **fixed geometric strata**. Track "
      "E weights calibration residuals **continuously** by similarity in a 7-dimensional context. Fixed strata give "
      "a per-stratum finite-sample guarantee. Continuous weighting adapts more smoothly, with no such guarantee. "
      "Measured here, it reduced the worst-hour deviation from 0.082–0.091 to 0.040–0.061 on the reused evaluation "
      "period, and a **residual gap remains**: no model reaches nominal in every hour. Cross-day correlation of "
      "10-minute residuals breaks exchangeability in practice, here as there.\n")
    a(f"![coverage by hour]({f_cov})\n")

    # 4
    a("## C4. α sweep: the precision–recall trade of interval-grounded checking\n")
    a(f"![alpha sweep]({f_alpha})\n")
    for k, name in NAMES.items():
        a(f"**{name}** (dev calibration surface, scheme {D['models'][k]['scheme']}, n claims per class per α = "
          f"{D['models'][k]['sweep'][0]['n_claims_per_class']})\n")
        rows = [[f"{r['alpha']:g}", pct(r["true_not_refuted"]), pct(r["false_10_not_refuted"]), pct(r["false_25_not_refuted"]),
                 f"{r['mean_half_width_w']:.1f}", f"{r['a7_count']} ({pct(r['a7_rate'], 2)})",
                 "—" if r["false_all_accepted_mean_offset_from_truth_w"] is None else f"{r['false_all_accepted_mean_offset_from_truth_w']:.1f}",
                 "—" if r["false_10_accepted_mean_distance_from_prediction_w"] is None else f"{r['false_10_accepted_mean_distance_from_prediction_w']:.1f}"]
                for r in D["models"][k]["sweep"]]
        a(table(["α", "true NOT_REFUTED", "false ±20.5 W NOT_REFUTED", "false ±51.25 W NOT_REFUTED",
                 "mean half-width (W)", "A7", "mean offset of NOT_REFUTED false claims from truth (W)",
                 "their mean distance from the prediction, ±20.5 W class (W)"], rows) + "\n")
    sh = D["shipped_alpha"]
    perf10 = next(r for r in D["models"]["performance"]["sweep"] if r["alpha"] == sh["alpha"])
    a(f"**Shipped α = {sh['alpha']:g}**, by the pre-registered rule: {sh['rule']}. At that α the PV performance "
      f"model leaves {pct(perf10['true_not_refuted'])} of true claims NOT_REFUTED and "
      f"{pct(perf10['false_10_not_refuted'])} / {pct(perf10['false_25_not_refuted'])} of the ±20.5 / ±51.25 W false "
      "claims, so the verifier's level is unchanged. The same rule would return α = "
      + ", ".join(f"{v:g} at {NAMES[k].split(', ')[1]}" for k, v in sh["would_be_alpha_forecasters"].items())
      + " for the forecasters: their intervals are wider, so a tolerable false-accept rate needs a lower level. These "
      "are reported, not shipped: the forecast tool has no interval verifier (D3). Untimed queries keep 0.10. At "
      "α = 0.01 A7 binds: the ESS threshold rises to 99 and A7 abstains on 1,563 of the performance model's dev "
      "points, which is why that model's true-claim rate falls at that level.\n")

    # 5
    a("## C5. The covariate-measurability audit\n")
    a("**Passed, on every path, including D1** (`a7_measurability_audit.md`). The A7 decision reads the query "
      "context (time, measured input irradiance or the origin's clear-sky index, the model's prediction), the "
      "calibration contexts and, for D1, only the calibration weights. Whether the interval is finite depends on "
      "Σw alone. A7 is decided before any claimed or realised value is looked at.\n")
    a("**What the audit does not give.** A width-based rule passes the same audit, because the half-width is also "
      "a function of covariates and calibration residuals. Measurability therefore does not separate A7 from a "
      "width rule. And conditioning on any covariate event changes the accepted query's distribution relative to "
      "an unfiltered calibration set. Mondrian calibration avoids that by calibrating within the group; A7's "
      "interval does not. **No coverage guarantee on the accepted set follows from the audit, for either rule.** The "
      "measurements in C6 are what remain.\n")

    # 6
    a("## C6. Coverage on the accepted set, against a width rule at matched count (α = 0.10)\n")
    rows = []
    for k, name in NAMES.items():
        x = D["models"][k]["accepted_set_alpha_0.10"]
        rows.append([name, x["a7"]["abstained"], f"{x['a7']['picp_accepted']:.4f}", f"{x['a7']['gap_vs_nominal']:+.4f}",
                     f"{x['width']['picp_accepted']:.4f}", f"{x['width']['gap_vs_nominal']:+.4f}"])
    a("**Dev calibration surface.**\n")
    a(table(["model", "A7 abstentions", "PICP accepted, A7", "gap vs 0.90", "PICP accepted, width rule", "gap"], rows))
    a("\nA7 abstains on at most 10 points here, so the two rules cannot be told apart on this surface.\n")
    a("**Learning-curve blocks (dev only; calibration inside the block, queries outside).** Mean over the four "
      "starts.\n")
    rows = []
    for v in sorted(int(x) for x in L["by_volume"]):
        b = L["by_volume"][str(v)]
        runs = [r for r in L["runs"] if r["days"] == v]
        abst_a7 = np.mean([r["accepted_set"]["a7"]["picp_abstained"] for r in runs
                           if r["accepted_set"]["a7"]["picp_abstained"] is not None])
        rows.append([f"{v} d", pct(b["a7_rate_mean"]), f"{b['picp_all_mean']:.3f}", f"{b['picp_a7_accepted_mean']:.3f}",
                     f"{b['picp_a7_accepted_mean'] - NOMINAL:+.3f}", f"{abst_a7:.3f}", f"{b['picp_width_accepted_mean']:.3f}",
                     f"{b['picp_width_accepted_mean'] - NOMINAL:+.3f}"])
    a(table(["volume", "abstained (A7 = width count)", "PICP all queries", "PICP accepted, A7", "gap", "PICP abstained, A7",
             "PICP accepted, width rule", "gap"], rows))
    a("\nCoverage on the A7-accepted set is **well below nominal** at every volume, with gaps from −0.08 to −0.25 on "
      "the means and down to −0.50 in single blocks. The queries lie outside the block's season, so this is "
      "covariate shift, which neither rule corrects. A7 is not consistently better than the width rule at a matched "
      "count. It is worse at 7 and 30 days, better at 14 days, and within 0.03 of it (slightly below) from 61 days on. "
      "In 11 of the 12 blocks from 61 days "
      "on, the A7-abstained set covered **better** than the accepted set: A7 refused queries the interval had got "
      "right, the same pattern the selective-prediction literature reports for width rules. **The claim that a "
      "covariate-measurable abstention rule preserves coverage while a width rule does not is not supported by "
      "these data.** Per-stratum tables (hour, clear-sky index) and the abstained-set profiles are in "
      "`closeout_dev.json` and `closeout_lc.json`.\n")

    # 7
    a("## C7. A7 by learning-curve volume\n")
    a(f"![A7 by volume]({f_lc})\n")
    rows = []
    for v in sorted(int(x) for x in L["by_volume"]):
        runs = [r for r in L["runs"] if r["days"] == v]
        b = L["by_volume"][str(v)]
        q = np.mean([r["ess_quartiles"] for r in runs], axis=0)
        rows.append([f"{v} d", f"{int(np.mean([r['n_calibration'] for r in runs]))}", pct(b["a7_rate_mean"]),
                     f"{pct(b['a7_rate_range'][0])} – {pct(b['a7_rate_range'][1])}",
                     f"{q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}", f"{b['dev_query_mae_mean']:.2f}"])
    a(table(["volume", "mean calibration rows", "A7 firing rate (mean)", "range over starts",
             "ESS quartiles (mean over starts) vs threshold 9", "dev-query MAE (W)"], rows))
    a(f"\nA7 fires on nearly every out-of-block query at one week (98 %), and on 35 % at two months, 19 % at three "
      f"months and 15 % at six months. It never falls below the pre-registered 5 %, so **the A7 crossover is not "
      f"reached within six months** (`a7_crossover_days` = {L['a7_crossover_days']}). Part A's accuracy crossover, "
      f"where the mean learning-curve MAE first beats the physics model, is **{L['accuracy_crossover_days_part_a']} "
      "days**, measured on the reused evaluation period. The two do not coincide. Accuracy catches up with physics "
      "at three months, while A7 still judges 15–19 % of out-of-season queries to lack comparable calibration data at "
      "three to six months. The two are measured on different surfaces (A7: dev queries outside the block; "
      "accuracy: the evaluation period) and are reported side by side, not merged. Note: the 30-day block from "
      "1 July holds the same rows as the 14-day block (July has a data gap).\n")

    # 8
    a("## C8. Confidence, split by group, with the component labelled\n")
    rows = [[r["qid"], r["group"], r["cell"], r["basis"].replace("_", " "), f"{r['prediction_reliability_old']:.4f}",
             f"{r['prediction_reliability_new']:.4f}", f"{r['score_before']:.4f}", f"{r['score_after']:.4f}"]
            for r in C["rows"]]
    a(table(["dev question", "group", "cell", "basis", "component before", "after", "score before", "score after"], rows))
    a("\n" + table(["group", "n", "component after (range)", "mean score before → after", "bucket changes"],
                   [[g, v["n"], f"{v['range_component_new'][0]:.4f}–{v['range_component_new'][1]:.4f}",
                     f"{v['mean_score_before']:.4f} → {v['mean_score_after']:.4f}", v["bucket_changes"]]
                    for g, v in C["groups"].items()]))
    a("\nFor untimed queries (and the forecast tool) the component is the split interval's coverage in its own Gt "
      "stratum, about 0.90 **by construction**. It is a tautology, not a measurement, and it is labelled so in the "
      "trace (`basis: by_construction`), in the UI detail and here. Only a timed what-if query reads a **measured**, "
      "out-of-fold hour cell of the context-aware interval. One dev question (T3-05) qualifies; its tool call was "
      "re-run locally on the selected model, with no LLM call. **Deviation D2:** untimed queries read their cell "
      "from the performance model's data, because no out-of-fold residuals exist for the environment-only model. "
      "The component is kept, and labelled.\n")

    # 9
    a("## C9. Deployment scope\n")
    a("**Context-aware conformal is deployed on one path of four.** Only the agent's timed what-if path "
      "(`predict_conditional` with a timestamp, default site) uses the selected model, its context-aware interval and "
      "A7 (deviation D3). Day-ahead, the API and the forecast tool keep the deployed models and the split interval. "
      "Paper text must not say the system uses context-aware conformal. It says the what-if path does: worst-hour "
      "coverage deviation 0.087 → 0.061 and mean width 10.3 → 9.9 W for the PV performance model on the reused "
      "evaluation period.\n")
    a("**Housekeeping.** The UI rebuild and the activity-history work were committed on their own branch, "
      "**`ui-rebuild`** (`825a1d6`, from `master`), merged into `prediction-v2` (`3dfee30`). The v2-only UI edits "
      "(the A7 title, the ESS line on the abstention card, NOT_REFUTED rendering, task-name labels) are `139d13a` on "
      "`prediction-v2`. `master` is untouched (`13d3559`). Three tests fail on this branch by design: "
      "`test_api.py::test_ask_returns_the_whole_glass_box_from_one_response` (every functional assertion passes; it "
      "stops at the provenance line), "
      "`test_api.py::test_app_is_not_in_debug_and_src_pipeline_files_are_byte_identical_to_the_run_commit` and "
      "`test_site_estimate.py::test_router_and_pipeline_are_untouched`. In each, the guard correctly detects that "
      "`src/` changed since the run commit. Separately, "
      "`test_site_estimate.py::test_dashboard_page_shows_assumptions_beside_the_numbers` was already failing before "
      "this branch and is unrelated. The SHA-256 hashes in `lock_manifest.json` still match "
      f"({'confirmed' if manifest['lock_manifest_still_matches'] else 'MISMATCH'}). The saved model and data hashes "
      "after the closeout are in `closeout_manifest.json`.\n")

    # 10
    a("## C10. What got worse\n")
    a("\n".join([
        "- **The accepted-set claim did not survive measurement.** A7's accepted set under-covers badly out of season, "
        "and A7 is not better than a width rule at a matched count (C6).",
        "- **The A7 crossover is not reached within six months, and does not coincide with the 91-day accuracy "
        "crossover** (C7).",
        "- **NOT_REFUTED still counts as passing** in the graph and in `verification_pass_rate`, because the graph is "
        "frozen. Only the reader-facing verdict is weaker.",
        "- **The α sweep could not be run on the evaluation period**, because per-row outputs were never stored. Its "
        "numbers are dev-surface numbers.",
        "- **The forecasters would need α = 0.20–0.30** for a false-accept rate the performance model reaches at 0.10. "
        "Interval-grounded checking is much weaker on forecasts than on the performance model.",
        "- **The timed confidence group has one member.** Its \"measured\" label is real, but n = 1 says nothing "
        "about its typical value.",
    ]) + "\n")

    # 11
    a("## C11. What the paper may claim\n")
    a("1. We are not aware of prior work in which the verdict on a numerical claim about a predicted quantity is "
      "whether it lies inside a conditionally valid conformal interval, reported three-valued (NOT_REFUTED, REFUTED, "
      "no valid interval), nor of an abstention trigger derived from the effective calibration sample size.\n"
      "2. On one PV site, the level α of interval-grounded checking trades true claims left NOT_REFUTED against "
      "false claims left NOT_REFUTED, and the trade worsens with forecast horizon (measured on the dev calibration "
      "surface, α ∈ {0.30, …, 0.01}).\n"
      "3. We verify that our abstention criterion is a measurable function of the covariates and the calibration "
      "set alone, and we measure coverage on the accepted set under that condition. On this site's learning-curve "
      "blocks, coverage on the accepted set stayed below nominal, and was not better than that of a width-based rule "
      "at the same acceptance rate.\n"
      "4. The stratum-dependent miscoverage of pooled split-conformal intervals reported for PV fault detection "
      "(Applied Sciences 16(20):10156) recurs, in its direction predicted by an absolute conformity score, for PV "
      "power prediction on different hardware; continuous context weighting reduced it without removing it.\n")
    a("Not claimed: conformal prediction, selective prediction, abstention, Mondrian calibration, risk–coverage "
      "analysis, or any guarantee on the accepted set. The earlier claim that covariate-measurable abstention "
      "\"preserves conformal coverage on the accepted set\" is withdrawn. The audit does not establish it, and the "
      "measurement contradicts it here.\n")
    return S
