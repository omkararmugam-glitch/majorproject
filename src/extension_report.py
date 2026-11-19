"""Assemble ``artifacts/dayahead_extension.md`` (Checkpoint 5) from the result JSONs.

Every figure here is read from a results file; nothing is typed in by hand.
"""
from __future__ import annotations

from pathlib import Path

from src.config import CFG
from src.models import RESULTS_DIR
from src.utils.io import load_json

EXTENSION_MD = CFG.MODELS_DIR.parent / "dayahead_extension.md"
COND_SETS = ("env", "env_time", "env_solar", "env_time_solar")


def _f(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _run(summary: dict, name: str) -> dict:
    return next(r for r in summary["runs"] if r["name"] == name)


def conditional_comparison_md() -> str:
    rows, have = [], {}
    for fs in COND_SETS:
        p = RESULTS_DIR / f"conditional_{fs}.json"
        if p.exists():
            have[fs] = load_json(p)
    if not have:
        return ""
    ref = have.get("env_time")
    ref_test = _run(ref, ref["selected_model"])["result"]["mae"] if ref else None
    for fs, s in have.items():
        sel = _run(s, s["selected_model"])
        bt = _run(s, s["best_on_test"])
        rows.append(f"| `{fs}` | {len(s['features'])} | {sel['name']} | {_f(sel['cv_mae'])} ± {_f(sel['cv_std'])} | "
                    f"{_f(sel['result']['mae'])} | {_f(sel['result']['r2'], 4)} | {bt['name']} ({_f(bt['result']['mae'])}) | "
                    + (f"{100 * (sel['result']['mae'] / ref_test - 1):+.1f} %" if ref_test else "-") + " |")
    from src.features import TIMED_CONDITIONAL_SETS
    from src.predict import promotion_decision
    dec = promotion_decision("conditional_env_time", [f"conditional_{fs}" for fs in TIMED_CONDITIONAL_SETS[1:]])
    gate = [f"| `{c}` | {_f(v['cv_mae'], 3)} | {v['folds_won']}/{v['n_folds']} | "
            f"{'yes' if v['promoted_eligible'] else 'no'} |" for c, v in dec["challengers"].items()]
    return "\n".join([
        "## Task 2a — conditional model with solar-geometry features",
        "",
        "Identical whole-day hold-out and month-blocked rolling-origin CV as Task A (the protocol already in "
        "use; the brief's \"day-blocked K-fold\" refers to the same day-blocked splitting). Previous models are "
        "kept; nothing was overwritten. New features: solar elevation/azimuth/zenith, air mass, clear-sky GHI "
        "and POA, and clearsky_index = Gt / clear-sky POA (denominator floored at "
        f"{CFG.CLEARSKY_MIN_W:g} W/m², clipped to {CFG.CLEARSKY_INDEX_CLIP}).",
        "",
        "| Feature set | # features | CV-selected model | CV MAE | Test MAE | Test R² | Best on test | vs env_time test MAE |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"**Promotion gate** ({dec['rule']}; the test set is never used). Incumbent `conditional_env_time`, "
        f"CV MAE {dec['incumbent_cv_mae']:.3f}:",
        "",
        "| Challenger | CV MAE | Paired folds won | Promoted? |",
        "|---|---|---|---|",
        *gate,
        "",
        f"**Time-aware model used by `predict_conditional(timestamp=…)` and day-ahead: `{dec['chosen']}`.**",
    ])


def forecast_comparison_md() -> str:
    out = ["## Task 2b — short-horizon forecast with clear-sky-index features", "",
           "Added: clear-sky index at t and over the last 30 min, clear-sky POA at t and at the target time "
           "(pure geometry, known in advance; measured Gt(t+h) is still never used), solar elevation at the "
           "target, and the physical clear-sky-index persistence estimate CSI(t)·clear-sky POA(t+h). Skill is "
           "against the best simple baseline on test, named per row (unchanged reference set).", "",
           "| Horizon | Variant | CV-selected model | CV MAE | Test MAE | Reference baseline (test MAE) | Skill vs reference | Folds beaten (CV) |",
           "|---|---|---|---|---|---|---|---|"]
    any_ = False
    for h in CFG.FORECAST_HORIZONS:
        for suffix, label in (("", "lags"), ("_solar", "lags + clear-sky")):
            p = RESULTS_DIR / f"forecast_h{h}{suffix}.json"
            if not p.exists():
                continue
            any_ = True
            s = load_json(p)
            sel = s["selected_model"]
            vb = s["vs_baselines"][sel]["vs_best_test"]
            vcv = s["vs_baselines"][sel]["vs_best_cv"]
            ref = vb["reference"]
            out.append(f"| {h} min | {label} | {sel} | {_f(s['vs_baselines'][sel]['cv_mae'])} | "
                       f"{_f(s['vs_baselines'][sel]['test_mae'])} | {ref} ({_f(s['vs_baselines'][ref]['test_mae'])}) | "
                       f"{100 * vb['test_skill']:+.1f} % | {vcv['folds_beaten']}/{vcv['n_folds']} |")
    if any_:
        from src.predict import promotion_decision
        out += ["", "Promotion gate per horizon (lower mean CV MAE AND a strict majority of paired CV folds):", "",
                "| Horizon | Incumbent CV MAE | Solar variant CV MAE | Paired folds won | Model used |",
                "|---|---|---|---|---|"]
        for h in CFG.FORECAST_HORIZONS:
            try:
                d = promotion_decision(f"forecast_h{h}", [f"forecast_h{h}_solar"])
            except FileNotFoundError:
                continue
            c = d["challengers"].get(f"forecast_h{h}_solar")
            if c:
                out.append(f"| {h} min | {d['incumbent_cv_mae']:.3f} | {c['cv_mae']:.3f} | "
                           f"{c['folds_won']}/{c['n_folds']} | `{d['chosen']}` |")
    return "\n".join(out) if any_ else ""


def tier2_md() -> str:
    p = RESULTS_DIR / "tier2.json"
    if not p.exists():
        return ""
    s = load_json(p)
    w, mt, dec = s["weather"], s["module_temperature"], s["decomposition"]
    lines = [
        "## Task 4 — Tier 2: ERA5 reanalysis inputs vs on-site measurement",
        "",
        f"Model: `{s['model']}`. Alignment: {s['alignment']}. Rows: {s['n_whole_hour_rows']} whole-hour samples "
        f"matched; {s['n_scored_rows_all']} trainable rows scored ({s['n_scored_rows_test']} on held-out days). "
        f"**{s['n_excluded_era5_below_domain']} rows ({100 * s['excluded_frac']:.1f} %) were excluded because ERA5 "
        "POA irradiance was below 100 W/m² while the site measured ≥ 100** — in deployment those hours would be "
        "hard out-of-domain. Hours where ERA5 is sunny but the site was < 100 W/m² cannot be scored at all "
        "(source file pre-filtered), so Tier 2 is censored towards sunny site conditions and is optimistic.",
        "",
        "### 1. Weather variables, ERA5 vs measured (before any model)",
        "",
        "Bias = ERA5 − measured. ERA5 Gt is GHI transposed to the inferred plane (isotropic, using ERA5's own "
        "diffuse/direct split).",
        "",
        "| Variable | n | MAE | Bias | RMSE | r | Mean measured | Mean ERA5 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, lab in (("Gt_vs_instant", "Gt (W/m²) vs instantaneous sample"),
                   ("Gt_vs_hour_mean", "Gt (W/m²) vs measured hour mean"),
                   ("Tamb", "Tamb (°C) vs 2-m temperature"), ("WS", "WS (m/s) vs 10-m wind")):
        v = w[k]
        lines.append(f"| {lab} | {v['n']} | {_f(v['mae'])} | {v['bias']:+.2f} | {_f(v['rmse'])} | {_f(v['r'], 3)} | "
                     f"{_f(v['mean_measured'])} | {_f(v['mean_gridded'])} |")
    v = w["measured_instant_vs_hour_mean_Gt"]
    lines += ["", f"For scale: the measured instantaneous Gt differs from its own hour mean by MAE {_f(v['mae'])} "
                  "W/m² — the representativeness error any hourly source carries.", "",
              "ERA5 irradiance error by measured-Gt regime:", "",
              "| Measured Gt regime | n | MAE | Bias | r |", "|---|---|---|---|---|"]
    for r, v in w["Gt_by_regime"].items():
        lines.append(f"| {r} | {v['n']} | {_f(v['mae'], 1)} | {v['bias']:+.1f} | {_f(v['r'], 3)} |")
    lines += ["", "ERA5 irradiance error by month:", "", "| Month | n | MAE | Bias | r |", "|---|---|---|---|---|"]
    for m, v in w["Gt_by_month"].items():
        lines.append(f"| {int(m):02d} | {v['n']} | {_f(v['mae'], 1)} | {v['bias']:+.1f} | {_f(v['r'], 3)} |")

    lines += ["", "### 2. Module-temperature estimate (Temp_Mid_avg is not a weather variable)", "",
              "Each standard model driven by MEASURED Gt/Tamb/WS (10-min, trainable rows); chosen on dev days.", "",
              "| Model | Dev MAE | Dev bias | Test MAE | Test bias | Test r |", "|---|---|---|---|---|---|"]
    for k, v in mt["candidates"].items():
        star = " **(chosen)**" if k == mt["chosen"] else ""
        lines.append(f"| {k}{star} | {_f(v['dev']['mae'])} | {v['dev']['bias']:+.2f} | {_f(v['test']['mae'])} | "
                     f"{v['test']['bias']:+.2f} | {_f(v['test']['r'], 3)} |")

    lines += ["", "### 3. Model performance and the Tier 1 → Tier 2 degradation, decomposed", "",
              "Same rows in every column (whole-hour rows with ERA5 Gt ≥ 100 and a complete measured hour). "
              "Sequential: each step swaps one more input to its Tier 2 form.", ""]
    order = ["S0_measured", "S1_hour_mean", "S2_+est_module_temp", "S3_+era5_irradiance", "S4_tier2_full_era5"]
    labels = {"S0_measured": "S0 measured, instantaneous (Tier 1)", "S1_hour_mean": "S1 + hour-mean inputs (resolution)",
              "S2_+est_module_temp": "S2 + estimated module temperature", "S3_+era5_irradiance": "S3 + ERA5 irradiance",
              "S4_tier2_full_era5": "S4 + ERA5 air temperature & wind (Tier 2)"}
    for setname, title in (("test_days", "Held-out days (primary)"), ("all_days", "All days (stability check; "
                                                                                    "model in-sample on dev days)")):
        d = dec[setname]
        lines += [f"**{title}** — degradation factor Tier 2 / Tier 1 = **{d['degradation_factor']:.1f}×**", "",
                  "| Step | MAE | RMSE | R² | nMAE | ΔMAE | Share of gap |", "|---|---|---|---|---|---|---|"]
        for k in order:
            v = d[k]
            inc = v.get("increment_mae")
            share = d["share_of_gap_pct"].get(k)
            lines.append(f"| {labels[k]} | {_f(v['mae'])} | {_f(v['rmse'])} | {_f(v['r2'], 3)} | {_f(v['nmae_pct'], 1)} % | "
                         f"{'-' if inc is None else f'{inc:+.2f}'} | {'-' if share is None else f'{share:.0f} %'} |")
        lines += ["", "One input at a time from S0 (order-free view):", "", "| Swap only | MAE | ΔMAE vs S0 |",
                  "|---|---|---|"]
        for k, lab in (("only_hour_mean", "hour-mean inputs"), ("only_est_module_temp", "estimated module temperature"),
                       ("only_era5_irradiance", "ERA5 irradiance"), ("only_era5_tamb_ws", "ERA5 Tamb & wind")):
            lines.append(f"| {lab} | {_f(d[k]['mae'])} | {d[k]['mae'] - d['S0_measured']['mae']:+.2f} |")
        lines.append("")

    st = s["stratified"]["S4_tier2_full_era5"]
    s0 = s["stratified"]["S0_measured"]
    lines += ["### 4. Tier 2 stratified (held-out days; strata by MEASURED conditions)", "",
              "| Stratum | n | Tier 1 MAE | Tier 2 MAE | Tier 2 R² |", "|---|---|---|---|---|"]
    for k in sorted(st["by_regime"]):
        if k.startswith(("gt:", "tod:")):
            a, b = s0["by_regime"][k], st["by_regime"][k]
            lines.append(f"| {k} | {b['n']} | {_f(a['mae'])} | {_f(b['mae'])} | {_f(b['r2'], 3)} |")
    for m in sorted(st["by_month"], key=int):
        a, b = s0["by_month"][m], st["by_month"][m]
        lines.append(f"| month:{int(m):02d} | {b['n']} | {_f(a['mae'])} | {_f(b['mae'])} | {_f(b['r2'], 3)} |")

    rel = s["reliability_by_input_regime"]
    lines += ["", "### 5. Tier 2 error figures stored in the model metadata (source of day-ahead `expected_mae`)", "",
              "Regime = the gridded INPUT Gt (what is known when forecasting). Always returned with "
              "`expected_mae_extrapolated=True`: Tier 2 is a lower bound on day-ahead error.", "",
              "| Input Gt regime | n | MAE | 90 % abs-error band | Source |", "|---|---|---|---|---|"]
    for k, v in rel.items():
        lines.append(f"| {k} | {v['n']} | {_f(v['mae'])} | ±{_f(v['q90_abs_error'])} | {v.get('source', 'held-out days')} |")
    lines += ["", f"Tier 1 headline for this model (10-min held-out test set): {_f(s['tier1_headline_mae'])} W."]
    return "\n".join(lines)


def site_md() -> str:
    p = CFG.MODELS_DIR.parent / "site_inference.json"
    if not p.exists():
        return ""
    r = load_json(p)
    lr, tf = r["location_region"], r["tilt_refit"]
    return "\n".join([
        "## Task 1 — inferred site (full report: `site_inference.md`)", "",
        f"**{r['latitude']:.1f}° N, {r['longitude']:.2f}° E, tilt {r['tilt']:.0f}°, azimuth 180°, Gt = "
        f"{'POA' if r['gt_is_poa'] else 'GHI'}, time = UTC{r['chosen_utc_offset']:+g}** — inferred from data, not "
        f"supplied. Uncertainty: latitude {lr['lat'][0]:.1f}–{lr['lat'][1]:.1f}°, longitude {lr['lon'][0]:.1f}–"
        f"{lr['lon'][1]:.1f}°, tilt {tf['tilt_region'][0]:.0f}–{tf['tilt_region'][1]:.0f}°. Climate-consistent: "
        f"{'yes' if r['climate_consistent'] else 'no'}.",
    ])


def write_extension_report(path: Path = EXTENSION_MD) -> Path:
    parts = ["# Part A extension — day-ahead forecasting (Checkpoint 5)", "",
             "| Tier | Weather input | Measurable on 2010 data? |", "|---|---|---|",
             "| 1 | On-site measured | yes |", "| 2 | Gridded reanalysis (ERA5) | yes — this report |",
             "| 3 | Live forecast (Open-Meteo) | no — `predict_dayahead`; Tier 2 is its lower bound |", "",
             site_md(), conditional_comparison_md(), forecast_comparison_md(), tier2_md()]
    path.write_text("\n\n".join(p for p in parts if p) + "\n", encoding="utf-8")
    return path
