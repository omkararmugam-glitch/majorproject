"""Print checkpoint summaries. Usage: python scripts/run_checkpoint.py 1"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from src.config import CFG
from src.utils.io import load_json


def checkpoint_1() -> None:
    """Section 14 CHECKPOINT 1: cleaning summary plus hard assertions."""
    import hashlib
    from run_pipeline import stage_clean
    from src.clean import derived_domain_from_report, load_clean
    from src.ingest import load_raw

    stage_clean()
    rep = load_json(CFG.CLEANING_REPORT_JSON)
    df = load_clean()
    raw = load_raw()

    bar = "=" * 72
    print(f"\n{bar}\nCHECKPOINT 1 - CLEANING\n{bar}")
    print(f"rows in         : {rep['rows_in']}")
    print(f"rows out        : {rep['rows_out']}")
    print(f"rows trainable  : {rep['rows_trainable']}")
    print(f"null target rows: {rep['null_target_rows']}")
    print(f"duplicates rm'd : {rep['duplicate_rows_removed']}")
    print(f"columns dropped : {rep['columns_dropped']}")
    print("\nflagged_counts (a row can match more than one rule):")
    for k, v in rep["flagged_counts"].items():
        print(f"  {k:<28} {v:>5}  ({100 * v / rep['rows_out']:.2f}%)")
    print("\nmonthly coverage (distinct days):")
    print("  " + "  ".join(f"{int(m):>2}:{d:>2}" for m, d in rep["monthly_coverage"].items()))
    print(f"  total days: {sum(rep['monthly_coverage'].values())}")

    gaps = rep["gaps"]
    days = [g for g in gaps if g["kind"] == "missing_days"]
    intra = [g for g in gaps if g["kind"] == "intraday"]
    print(f"\ndetected gaps: {len(days)} missing-day runs, {len(intra)} intra-day gaps")
    for g in days:
        print(f"  missing days  {g['start']} -> {g['end']}  ({g['duration']})")
    mins = sorted(int(g["duration"].split()[0]) for g in intra)
    print(f"  intra-day gap durations (min): min={mins[0]} median={mins[len(mins)//2]} max={mins[-1]}")
    print("  longest intra-day gaps:")
    for g in sorted(intra, key=lambda g: -int(g["duration"].split()[0]))[:5]:
        print(f"    {g['start']} -> {g['end']}  ({g['duration']})")

    notes = {n["rule"]: n for n in rep["notes"]}
    r = notes["ratio_anomaly"]
    print(f"\nratio rule: MAD z>{r['z_threshold']} or ratio>{r['hard_max']}; "
          f"robust sigma={r['robust_sigma']}; rows with ratio>0.30: {r['n_ratio_above_hard_max']}")
    print(f"  ratio_high with |dGt_20min|>100: {r['ratio_high_with_gt_ramp']}/{r['ratio_high']}, "
          f"ratio_low with ramp: {r['ratio_low_with_gt_ramp']}/{r['ratio_low']}")
    t = notes["temp_inversion_midday"]
    print(f"temp inversions: total={t['total_inversions']}, hours 06-08 legit (not flagged)="
          f"{t['legitimate_not_flagged']}, flagged 10-16={t['flagged']}, other hours unflagged="
          f"{t['other_hours_not_flagged']}")
    s = notes["stuck_sensor"]
    print(f"stuck sensor: flagged={s['flagged']}; Pmax adjacent repeats ignored="
          f"{s['pmax_adjacent_repeats_not_flagged']}")
    q = notes["quantization"]
    print(f"quantization: Pmax integer={q['pmax_all_integer']}, MAE floor ~{q['irreducible_mae_floor_w']} W")

    print(f"\n{bar}\nASSERTIONS\n{bar}")
    dom = derived_domain_from_report(rep)["irradiance"]
    assert dom["min"] == float(df.loc[df["is_trainable"], "irradiance"].min())
    print(f"[PASS] derived validity domain: irradiance {dom['min']:.4f} .. {dom['max']:.2f} W/m² "
          "(min/max of trainable rows; no hardcoded floor)")
    md5 = hashlib.md5(CFG.CLEAN_PARQUET.read_bytes()).hexdigest()
    print(f"[INFO] clean parquet md5 = {md5}")
    assert rep["null_target_rows"] == 171
    print(f"[PASS] null-target rows = {rep['null_target_rows']} == 171")
    frac = rep["flagged_counts"]["any_flag_total"] / rep["rows_out"]
    assert frac < CFG.MAX_FLAGGED_FRACTION
    print(f"[PASS] total flagged = {rep['flagged_counts']['any_flag_total']} "
          f"({frac:.2%}) < {CFG.MAX_FLAGGED_FRACTION:.0%}")
    assert len(df) == len(raw) == rep["rows_in"]
    print(f"[PASS] row count preserved: {len(raw)} -> {len(df)}")
    assert not df.loc[df[CFG.TARGET].isna(), "is_trainable"].any()
    print("[PASS] no null-target row is trainable")
    assert (df["is_trainable"] == (df["quality_flag"] == "")).all()
    print("[PASS] is_trainable == (quality_flag empty)")
    print(f"\nSaved: {CFG.CLEAN_PARQUET}\n       {CFG.CLEANING_REPORT_JSON}")


def checkpoint_2() -> None:
    """Section 14 CHECKPOINT 2: Task A comparison + stratified top-3 + leakage confirmation.

    Reads the cached results written by ``run_pipeline.py train-a`` (does not retrain).
    """
    from src.clean import clean_mapping
    from src.evaluate import comparison_table_md, result_from_dict, stratified_table_md
    from src.features import assert_no_leakage
    from src.models import RESULTS_DIR, load_model

    bar = "=" * 72
    for fs in ("env_time", "env"):
        path = RESULTS_DIR / f"conditional_{fs}.json"
        if not path.exists():
            print(f"[missing] {path} — run: python scripts/run_pipeline.py train-a")
            continue
        s = load_json(path)
        print(f"\n{bar}\nCHECKPOINT 2 - TASK A (conditional), feature set '{fs}'\n{bar}")
        print(f"features ({len(s['features'])}): {s['features']}")
        print(f"dev rows {s['n_dev']} | test rows {s['n_test']} on {s['n_test_days']} held-out days "
              f"(stratified by month, unflagged rows)")
        print(f"CV scheme: {s.get('cv_scheme', 'expanding_window')}; folds (label: n_val): "
              + ", ".join(f"{f.get('label', f.get('val_month'))}:{f['n_val']}" for f in s["folds"]))
        rows = [{"name": r["name"], "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
                 "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
                 "secs": r["result"]["train_seconds"]} for r in s["runs"]]
        print("\n" + comparison_table_md(rows))
        sm = s["simple_model"]
        print(f"\nbest simple model: {sm['best_simple_model']} is {sm['gap_pct']:.1f}% worse than "
              f"{sm['best_model']} on test MAE -> "
              f"{'COMPETITIVE' if sm['within_threshold'] else 'not within'} {sm['threshold_pct']:.0f}%")
        print(f"persisted (rule: {s['selection_rule']}): {s['selected_model']} | lowest test MAE: "
              f"{s['best_on_test']}")
        c = s["conformal"]
        print(f"90% conformal interval: test coverage {c['coverage']:.3f}, mean width {c['mean_width']:.2f} W")
        top = [result_from_dict(r["result"]) for r in sorted(s["runs"], key=lambda r: r["result"]["mae"])[:3]]
        print(f"\nStratified test MAE (W), top 3 by test MAE:\n")
        print(stratified_table_md(top, "mae"))

    print(f"\n{bar}\nLEAKAGE CHECK\n{bar}")
    mapping = clean_mapping()
    detected_leakage = set(mapping.leakage)
    print("detected leakage (src/leakage.py): "
          + ", ".join(f"{c} [{', '.join(v['rules'])}]" for c, v in sorted(mapping.leakage.items())))
    for fs in ("env_time", "env"):
        try:
            _, meta = load_model(f"conditional_{fs}")
        except FileNotFoundError:
            continue
        overlap = set(meta["features"]) & (detected_leakage | {CFG.TARGET})
        assert_no_leakage(meta["features"])
        assert not overlap
        print(f"[PASS] conditional_{fs} ({meta['model_name']}): persisted feature list "
              f"∩ (leakage ∪ target) = {overlap or '∅'}")


def checkpoint_3() -> None:
    """Section 14 CHECKPOINT 3: Task B per horizon with three simple baselines, skill against the best
    of them at each horizon, per-fold envelope provenance and the censoring diagnostic.

    Reads cached results written by ``run_pipeline.py train-b`` (does not retrain).
    """
    from src.clean import clean_mapping
    detected_leakage = set(clean_mapping().leakage)
    from src.evaluate import (baseline_diagnostics_md, censoring_md, comparison_table_md, forecast_summary_md,
                              persistence_verdict_md, result_from_dict, stratified_table_md, ALL_BASELINES,
                              REF_BASELINES)
    from src.features import assert_no_leakage
    from src.models import RESULTS_DIR, load_model

    bar = "=" * 72
    summaries = []
    for h in CFG.FORECAST_HORIZONS:
        path = RESULTS_DIR / f"forecast_h{h}.json"
        if not path.exists():
            print(f"[missing] {path} — run: python scripts/run_pipeline.py train-b")
            continue
        s = load_json(path)
        summaries.append(s)
        print(f"\n{bar}\nCHECKPOINT 3 - TASK B (forecast), horizon {h} min\n{bar}")
        print(f"origins: dev {s['n_dev']}, test {s['n_test']} on {s['n_test_days']} held-out days "
              f"(of {s['n_origins_total']} rows; rest fail the gap/day/flag mask)")
        rows = [{"name": r["name"] + (" (baseline)" if r["name"] in ALL_BASELINES else ""),
                 "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
                 "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
                 "secs": r["result"]["train_seconds"]} for r in s["runs"]]
        print("\n" + comparison_table_md(rows) + "\n")
        print(persistence_verdict_md(s) + "\n")
        print(baseline_diagnostics_md(s))
        runs = s["runs"]
        fitted = sorted([r for r in runs if r["name"] not in ALL_BASELINES], key=lambda r: r["result"]["mae"])[:3]
        shown = fitted + [next(r for r in runs if r["name"] == b) for b in REF_BASELINES]
        print("\nStratified test MAE (W), gt and ramp strata, top 3 fitted + the three simple baselines:\n")
        print("\n".join(line for line in stratified_table_md([result_from_dict(r["result"]) for r in shown],
                                                             "mae").splitlines()
                        if not line.startswith(("| month", "| temp:", "| tod:"))))
        print(f"\npersisted ({s['selection_rule']}; {s['selection_pool']}): {s['selected_model']}")
        print("\nCensoring diagnostic:\n" + censoring_md(s["censoring"]))

    print(f"\n{bar}\nHEADLINE - SKILL VS THE BEST SIMPLE BASELINE AT EACH HORIZON (reference named)\n{bar}")
    print(forecast_summary_md(summaries))
    print("\nPer-model verdict vs the reference baseline on test:")
    for s in summaries:
        vb = s["vs_baselines"]
        ref = s["baseline_diagnostics"]["reference_baseline_test"]
        others = {n: v for n, v in vb.items() if n != ref and n != "mean"}
        beat = sorted(n for n, v in others.items() if v["vs_best_test"]["beats_on_test"])
        lose = sorted(n for n, v in others.items() if not v["vs_best_test"]["beats_on_test"])
        print(f"  h={s['horizon_minutes']:>2} min | reference = {ref}")
        print(f"           | beats it:      {', '.join(beat) or 'NONE'}")
        print(f"           | does NOT beat: {', '.join(lose) or 'none'}")

    print(f"\n{bar}\nLEAKAGE CHECK\n{bar}")
    for h in CFG.FORECAST_HORIZONS:
        try:
            _, meta = load_model(f"forecast_h{h}")
        except FileNotFoundError:
            continue
        assert_no_leakage(meta["features"])
        bad = set(meta["features"]) & (detected_leakage | {CFG.TARGET, "irradiance"})
        assert not bad
        print(f"[PASS] forecast_h{h} ({meta['model_name']}): no leakage column, no raw Pmax, no Gt(t+h) among "
              f"{len(meta['features'])} features")


def show_result(title: str, r) -> None:
    """Pretty-print a PredictionResult, structured decision fields first."""
    print(f"\n--- {title}")
    iv = (f"[{r.prediction_interval[0]:.2f}, {r.prediction_interval[1]:.2f}]"
          if r.prediction_interval else "None")
    mae = f"{r.expected_mae:.2f} W" if r.expected_mae is not None else "None"
    print(f"  mode={r.mode.value} horizon={r.horizon_minutes} model={r.model_name} v{r.model_version}")
    pp = "None (no number on hard OOD)" if r.predicted_pmax is None else f"{r.predicted_pmax:.2f} W"
    print(f"  predicted_pmax = {pp}   interval = {iv}   expected_mae = {mae}   "
          f"regime = {r.regime}")
    print(f"  in_domain = {r.in_domain}   ood_reasons = {[x.value for x in r.ood_reasons]}")
    gridded = getattr(r, "weather_source", None) is not None and r.weather_source.value != "measured"
    state = ("FALLBACK: no estimate" if r.used_fallback else
             "HARD: no estimate" if r.expected_mae is None and not r.in_domain else
             "TIER 2 lower bound (extrapolated)" if gridded and r.expected_mae_extrapolated else
             "SOFT: extrapolated" if r.expected_mae_extrapolated else "validated")
    print(f"  weather_source = {r.weather_source.value}")
    print(f"  error-estimate state = {state}   expected_mae_extrapolated = {r.expected_mae_extrapolated}")
    print(f"  used_fallback = {r.used_fallback}   fallback_reason = {r.fallback_reason}   in_sample = {r.in_sample}"
          f"   measured_actual_available = {r.measured_actual_available}   observed_pmax = {r.observed_pmax}")
    for n in r.notes:
        print(f"    · {n}")


def checkpoint_4() -> None:
    """Section 14 CHECKPOINT 4: all three prediction functions, including out-of-domain calls."""
    import math
    from datetime import datetime

    import pandas as pd

    from src.contracts import HARD_OOD_REASONS, OODReason, PredictionResult, SOFT_OOD_REASONS
    from src.predict import _clean_frame, _test_days, predict_conditional, predict_forecast, predict_historical

    bar = "=" * 72
    results: list[tuple[str, object]] = []

    def run(title, fn, *a, **k):
        try:
            r = fn(*a, **k)
        except Exception as exc:  # the checkpoint must prove nothing raises
            print(f"\n--- {title}\n  !!! RAISED {type(exc).__name__}: {exc}")
            results.append((title, exc))
            return None
        show_result(title, r)
        results.append((title, r))
        return r

    print(f"\n{bar}\nCHECKPOINT 4 - predict_conditional\n{bar}")
    ts = datetime(2010, 6, 15, 12, 0)
    r_ok = run("in-domain, with timestamp (Gt=800, Tmod=50, Tamb=35, WS=2, 2010-06-15 12:00)",
               predict_conditional, 800, 50, 35, 2, timestamp=ts)
    run("in-domain, no timestamp (same values)", predict_conditional, 800, 50, 35, 2)
    r_low = run("OUT OF DOMAIN (hard): Gt = 50", predict_conditional, 50, 25, 20, 1, timestamp=ts)
    r_high = run("SOFT: Gt = 1500 (above training max ~1100, at the physical bound)",
                 predict_conditional, 1500, 60, 40, 2, timestamp=ts)
    r_vhigh = run("HARD: Gt = 1600 (above the 1500 W/m² physical bound)",
                  predict_conditional, 1600, 60, 40, 2, timestamp=ts)
    run("OUT OF DOMAIN (hard): Gt = 50, no timestamp (linear env model)", predict_conditional, 50, 25, 20, 1)
    r_soft = run("SOFT: Tmod = 75 C, WS = 15 m/s (physically ordinary, never seen in training)",
                 predict_conditional, 700, 75, 40, 15, timestamp=ts)
    run("HARD: Tmod = 95 C (outside cleaning plausibility bound 90 C)",
        predict_conditional, 700, 95, 40, 2, timestamp=ts)
    r_cold = run("HARD: Gt = 1000 with module 5 C colder than 40 C air",
                 predict_conditional, 1000, 35, 40, 1, timestamp=ts)
    r_multi = run("CHECK: Gt = 900, Tamb = 5 C, Tmod = 20 C (cold clear day: possible)",
                  predict_conditional, 900, 20, 5, 1, timestamp=ts)

    print(f"\n{bar}\nCHECKPOINT 4 - predict_forecast (held-out day, history up to origin)\n{bar}")
    df = _clean_frame()
    day = sorted(d for d in _test_days() if d.month == 4)[0]
    day_rows = df.loc[df[CFG.TIME_COL].dt.normalize() == day]
    origin = pd.Timestamp(day) + pd.Timedelta(hours=11)
    hist = day_rows.loc[day_rows[CFG.TIME_COL] <= origin]
    for h in CFG.FORECAST_HORIZONS:
        r = run(f"h={h} min from origin {hist[CFG.TIME_COL].iloc[-1]}", predict_forecast, hist, h)
        tgt = day_rows.loc[day_rows[CFG.TIME_COL] == hist[CFG.TIME_COL].iloc[-1] + pd.Timedelta(minutes=h),
                           CFG.TARGET]
        if r is not None and r.predicted_pmax is not None and len(tgt):
            print(f"    -> observed Pmax(t+h) = {tgt.iloc[0]:.0f} W, error {r.predicted_pmax - tgt.iloc[0]:+.2f} W; "
                  f"plain persistence would have said {hist[CFG.TARGET].iloc[-1]:.0f} W")
    r_fb = run("INSUFFICIENT HISTORY: origin = first sample of the day", predict_forecast, day_rows.iloc[:1], 30)
    print("\n--- API misuse (allowed to raise): untrained horizon h=20")
    try:
        predict_forecast(hist, 20)
        print("  did not raise")
    except ValueError as exc:
        print(f"  ValueError (expected): {exc}")

    print(f"\n{bar}\nCHECKPOINT 4 - predict_historical\n{bar}")
    test_ts = day_rows.loc[day_rows[CFG.TIME_COL].dt.hour == 12, CFG.TIME_COL].iloc[0]
    r_held = run(f"held-out day {test_ts}", predict_historical, test_ts.to_pydatetime())
    train_ts = df.loc[~df[CFG.TIME_COL].dt.normalize().isin(_test_days()) & df["is_trainable"]
                      & (df[CFG.TIME_COL].dt.hour == 12), CFG.TIME_COL].iloc[100]
    r_train = run(f"training day {train_ts}", predict_historical, train_ts.to_pydatetime())
    null_ts = df.loc[df[CFG.TARGET].isna(), CFG.TIME_COL].iloc[0]
    r_null = run(f"null-target (outage) row {null_ts}", predict_historical, null_ts.to_pydatetime())

    print(f"\n{bar}\nASSERTIONS\n{bar}")
    raised = [t for t, r in results if isinstance(r, Exception)]
    assert not raised, raised
    print(f"[PASS] {len(results)} calls, none raised; all returned PredictionResult: "
          f"{all(isinstance(r, PredictionResult) for _, r in results)}")
    assert r_low.in_domain is False and OODReason.GT_BELOW_DOMAIN in r_low.ood_reasons
    print(f"[PASS] Gt=50   -> in_domain=False, reasons={[x.value for x in r_low.ood_reasons]}")
    assert r_high.in_domain is False and OODReason.GT_ABOVE_RANGE in r_high.ood_reasons
    assert not set(r_high.ood_reasons) & HARD_OOD_REASONS
    print(f"[PASS] Gt=1500 -> soft, reasons={[x.value for x in r_high.ood_reasons]}")
    assert OODReason.PHYSICALLY_INCONSISTENT in r_vhigh.ood_reasons
    print(f"[PASS] Gt=1600 -> hard, reasons={[x.value for x in r_vhigh.ood_reasons]}")
    assert OODReason.PHYSICALLY_INCONSISTENT in r_cold.ood_reasons and OODReason.MULTIVARIATE not in r_cold.ood_reasons
    print(f"[PASS] cold module at 1000 W/m² -> {[x.value for x in r_cold.ood_reasons]} (hard)")
    assert set(r_soft.ood_reasons) <= SOFT_OOD_REASONS and not set(r_soft.ood_reasons) & HARD_OOD_REASONS
    print(f"[PASS] 75 °C / 15 m/s -> soft only: {[x.value for x in r_soft.ood_reasons]}")
    print(f"[INFO] Gt=900, Tamb=5, Tmod=20 -> {[x.value for x in r_multi.ood_reasons]}")
    model_calls = [r for _, r in results if not r.used_fallback]
    hard = [r for r in model_calls if set(r.ood_reasons) & HARD_OOD_REASONS]
    soft = [r for r in model_calls if not r.in_domain and r not in hard]
    ind = [r for r in model_calls if r.in_domain]
    assert all(r.expected_mae is None and r.prediction_interval is None and not r.expected_mae_extrapolated
               for r in hard)
    assert all(r.expected_mae is not None and r.prediction_interval is not None and r.expected_mae_extrapolated
               for r in soft)
    assert all(r.expected_mae is not None and not r.expected_mae_extrapolated for r in ind)
    print(f"[PASS] three-state expected_mae: {len(hard)} hard -> None; {len(soft)} soft -> nearest-regime value "
          f"with expected_mae_extrapolated=True; {len(ind)} in-domain -> validated value")
    assert r_ok.expected_mae is not None and r_ok.prediction_interval is not None
    print("[PASS] in-domain calls carry expected_mae and interval")
    assert r_fb.used_fallback is True and r_fb.fallback_reason == "insufficient_history"
    assert all(r.used_fallback is False for t, r in results if r is not r_fb)
    print("[PASS] fallback signalled by used_fallback/fallback_reason, not by a missing interval")
    assert r_held.in_sample is False and r_train.in_sample is True and r_null.measured_actual_available is False
    assert r_held.measured_actual_available is True and r_held.observed_pmax is not None and r_null.observed_pmax is None
    print("[PASS] historical: in_sample False/True on held-out/training day; measured_actual_available False "
          "on the outage row")
    from src.registry import site_metadata
    lo, hi = 0.0, 300.0                  # the frozen site's model record: power_bounds [0, 300]
    from src.contracts import HARD_OOD_REASONS
    for _, r in results:
        if set(r.ood_reasons) & HARD_OOD_REASONS:
            assert r.predicted_pmax is None and r.expected_mae is None and r.prediction_interval is None
        else:
            assert math.isfinite(r.predicted_pmax) and lo <= r.predicted_pmax <= hi
    print(f"[PASS] hard OOD -> predicted_pmax None; every other prediction finite and within the frozen site's "
          f"power bounds {(lo, hi)}")


def checkpoint_5() -> None:
    """CHECKPOINT 5 (day-ahead extension): site, solar features, Tier 2, predict_dayahead, profile."""
    import pandas as pd

    from src.contracts import HARD_OOD_REASONS, OODReason, PredictionMode, WeatherSource
    from src.extension_report import write_extension_report
    from src.features import TIMED_CONDITIONAL_SETS
    from src.models import RESULTS_DIR
    from src.predict import (format_energy, predict_day_profile, predict_dayahead, promotion_decision,
                             timed_conditional_model)

    print("=" * 78 + "\nCHECKPOINT 5 — day-ahead extension\n" + "=" * 78)
    site = load_json(CFG.MODELS_DIR / CFG.FROZEN_EVALUATION_SITE_ID / "site_inference.json")
    lr, tf = site["location_region"], site["tilt_refit"]
    print("\n[1] Site (INFERRED from data, not supplied)")
    print(f"  latitude {site['latitude']:.2f} N (geometry {site['region']['lat']}, ERA5 {lr['lat']})")
    print(f"  longitude {site['longitude']:.2f} E (ERA5 region {lr['lon']}); time = UTC{site['chosen_utc_offset']:+g}")
    print(f"  tilt {site['tilt']:.0f} deg (region {tf['tilt_region']}); azimuth 180 (scan best {site['azimuth_best']:.0f})")
    print(f"  Gt is {'POA' if site['gt_is_poa'] else 'GHI'}: GHI RMSE {tf['ghi_rmse_at_site']:.1f} vs tilted "
          f"{tf['rmse']:.1f} W/m2; climate consistent = {site['climate_consistent']}")
    reg = site_metadata(CFG.FROZEN_EVALUATION_SITE_ID)
    assert reg["latitude"] == round(site["latitude"], 2) and reg["tilt"] == site["tilt"]
    print("[PASS] the site's own record holds the inferred site")

    print("\n[2] Conditional CV scheme and solar-geometry features")
    print(f"  CV scheme per task: {dict(CFG.CV_SCHEME_BY_TASK)}")
    for fs in ("env", "env_time", "env_solar", "env_time_solar"):
        sm = load_json(RESULTS_DIR / f"conditional_{fs}.json")
        old = RESULTS_DIR / "cv_expanding" / f"conditional_{fs}.json"
        om = load_json(old) if old.exists() else None
        sel = next(r for r in sm["runs"] if r["name"] == sm["selected_model"])
        print(f"  conditional_{fs:15s} [{sm.get('cv_scheme')}] {sel['name']:18s} CV {sel['cv_mae']:.3f}  "
              f"test MAE {sel['result']['mae']:.3f}"
              + (f"   | expanding-window selected {om['selected_model']}" if om else ""))
        assert sm.get("cv_scheme") == "day_blocked_kfold"
    assert timed_conditional_model() == "conditional_env_time"
    print(f"  ACTIVE time-aware conditional model: {timed_conditional_model()} (non-solar, by decision)")
    print("[PASS] conditional task uses day-blocked K-fold; active conditional model has no solar features")
    for h in CFG.FORECAST_HORIZONS:
        for suf in ("", "_solar"):
            sm = load_json(RESULTS_DIR / f"forecast_h{h}{suf}.json")
            sel = sm["selected_model"]
            vb = sm["vs_baselines"][sel]["vs_best_test"]
            print(f"  forecast_h{h}{suf:7s} {sel:18s} test MAE {sm['vs_baselines'][sel]['test_mae']:.3f}  "
                  f"skill vs {vb['reference']} {100 * vb['test_skill']:+.1f}%")
        d = promotion_decision(f"forecast_h{h}", [f"forecast_h{h}_solar"], CFG.FROZEN_EVALUATION_SITE_ID)
        print(f"    -> h={h} model in use: {d['chosen']}")

    t2 = load_json(RESULTS_DIR / "tier2.json")
    print("\n[3] ERA5 vs measured weather (bias = ERA5 - measured)")
    for k in ("Gt_vs_instant", "Gt_vs_hour_mean", "ambient_temp", "wind_speed"):
        v = t2["weather"][k]
        print(f"  {k:16s} MAE {v['mae']:7.2f}  bias {v['bias']:+7.2f}  r {v['r']:.3f}  n={v['n']}")
    print("\n[4] Module-temperature estimate vs measured Temp_Mid_avg (chosen on dev days)")
    mt = t2["module_temperature"]
    for k, v in mt["candidates"].items():
        print(f"  {k:38s} test MAE {v['test']['mae']:.2f}  bias {v['test']['bias']:+.2f}"
              + ("   <- chosen" if k == mt["chosen"] else ""))
    assert mt["chosen"] == CFG.MODULE_TEMP_MODEL, "config MODULE_TEMP_MODEL must match the dev-day choice"
    print("\n[5] Tier 2 model performance and degradation (held-out days)")
    d = t2["decomposition"]["test_days"]
    for k in ("S0_measured", "S1_hour_mean", "S2_+est_module_temp", "S3_+era5_irradiance", "S4_tier2_full_era5"):
        v = d[k]
        inc = v.get("increment_mae")
        print(f"  {k:24s} MAE {v['mae']:6.2f} RMSE {v['rmse']:6.2f} R2 {v['r2']:.3f} nMAE {v['nmae_pct']:5.1f}%"
              + (f"  +{inc:.2f} ({d['share_of_gap_pct'][k]:.0f}% of gap)" if inc is not None else ""))
    print(f"  degradation factor Tier2/Tier1 = {d['degradation_factor']:.2f}x; "
          f"{t2['n_excluded_era5_below_domain']} rows excluded (ERA5 Gt < 100)")
    bc, pt = t2["bias_correction"], d["partition"]
    print(f"  ERA5 monthly {bc['form']} correction (dev days only): Tier 2 corrected MAE "
          f"{d['S4c_tier2_corrected']['mae']:.2f} W -> gap {pt['gap_mae']:.2f} W = systematic "
          f"{pt['systematic_mae']:.2f} ({pt['systematic_pct']:.0f}%) + random {pt['random_mae']:.2f} "
          f"({pt['random_pct']:.0f}%)")
    print("  CAVEAT: reanalysis-only; does NOT transfer to the forecast API; NOT applied in predict_dayahead")
    for n in t2["neighbour_sensitivity"]:
        print(f"  neighbour {n['lat']:.2f},{n['lon']:.2f}{' (chosen)' if n['chosen'] else '         '} "
              f"Gt MAE {n['gt_mae']:6.1f}  Tier 2 MAE {n['tier2_mae_test']:5.2f}")

    print("\n[6] predict_dayahead (live Open-Meteo forecast)")
    off = pd.Timedelta(hours=site_metadata(CFG.FROZEN_EVALUATION_SITE_ID)["utc_offset_hours"])
    today = (pd.Timestamp.now(tz="UTC").tz_localize(None) + off).normalize()
    tomorrow = today + pd.Timedelta(days=1)
    r1 = predict_dayahead(tomorrow + pd.Timedelta(hours=12))
    show_result(f"tomorrow {tomorrow.date()} 12:00 at the inferred site", r1)
    r2 = predict_dayahead(tomorrow + pd.Timedelta(hours=12), latitude=26.24, longitude=73.02,
                          rated_capacity_w=site_metadata(CFG.FROZEN_EVALUATION_SITE_ID)["rated_capacity_w"])
    show_result("tomorrow 12:00 at an UNREGISTERED location (26.24 N, 73.02 E, same tilt, 205 W) -> physics", r2)
    r3 = predict_dayahead(tomorrow + pd.Timedelta(hours=6))
    show_result("tomorrow 06:00 at the inferred site (before sunrise)", r3)
    for r in (r1, r2, r3):
        assert r.weather_source is WeatherSource.FORECAST and r.mode is PredictionMode.FORECAST
    if not r1.used_fallback:
        assert r1.expected_mae is None or r1.expected_mae_extrapolated
        assert OODReason.SITE_EXTRAPOLATION in r2.ood_reasons
        assert r2.model_name == "pvwatts_physics" and any("PHYSICS FALLBACK" in n for n in r2.notes)
        print("\n[PASS] unregistered location -> physics fallback, stated in model_name and notes")
        from src.models import load_model
        rel = load_model(timed_conditional_model())[1]["tier2"]["reliability_by_input_regime"]
        worst = max(v["mae"] for k, v in rel.items() if k != "global")
        assert r2.expected_mae is not None and r2.expected_mae >= worst - 1e-9 and r2.expected_mae >= r1.expected_mae
        print(f"\n[PASS] unvalidated site: expected_mae {r2.expected_mae:.2f} W >= worst Tier 2 band {worst:.2f} W "
              f">= inferred-site {r1.expected_mae:.2f} W")
        assert r3.in_domain is False and OODReason.GT_BELOW_DOMAIN in r3.ood_reasons and r3.expected_mae is None
        assert r3.predicted_pmax is None
        print("\n[PASS] weather_source=forecast; Tier 2 expected_mae flagged extrapolated; other site = soft "
              "site_not_validated (physics); forecast Gt < 100 -> in_domain=False, gt_below_100, no estimate")
    r4 = predict_dayahead(tomorrow + pd.Timedelta(hours=12), latitude=26.24, longitude=73.02)
    assert r4.predicted_pmax is None and r4.fallback_reason == "no_model_for_site"
    print("[PASS] unregistered location without rated capacity -> no prediction, fallback_reason=no_model_for_site")

    print("\n[7] predict_day_profile (tomorrow, inferred site)")
    prof = predict_day_profile(tomorrow)
    if prof.empty:
        print("  forecast unavailable:", prof.attrs.get("error"))
    else:
        show = prof.copy()
        show[CFG.TIME_COL] = pd.to_datetime(show[CFG.TIME_COL]).dt.strftime("%H:%M")
        print(show[[CFG.TIME_COL, "irradiance", "ambient_temp", "wind_speed", "module_temp", "predicted_pmax",
                    "in_domain", "expected_mae",
                    "counted_in_energy", "ood_reasons"]].round(1).to_string(index=False))
    print("  " + format_energy(prof))
    assert "EXCLUDES" in format_energy(prof)
    print("\nwrote", write_extension_report())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=[1, 2, 3, 4, 5])
    n = p.parse_args().n
    {1: checkpoint_1, 2: checkpoint_2, 3: checkpoint_3, 4: checkpoint_4, 5: checkpoint_5}.get(n, lambda: (_ for _ in ()).throw(
        NotImplementedError(f"checkpoint {n} is implemented in a later phase")))()


if __name__ == "__main__":
    main()
