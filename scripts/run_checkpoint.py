"""Print checkpoint summaries. Usage: python scripts/run_checkpoint.py 1"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from src.config import CFG
from src.utils.io import load_json


def checkpoint_1() -> None:
    """Section 14 CHECKPOINT 1: cleaning summary plus hard assertions."""
    from run_pipeline import stage_clean
    import pandas as pd
    from src.ingest import load_raw

    stage_clean()
    rep = load_json(CFG.CLEANING_REPORT_JSON)
    df = pd.read_parquet(CFG.CLEAN_PARQUET)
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
    gt_min = float(raw["Gt"].min())
    assert gt_min >= CFG.GT_DOMAIN_MIN
    print(f"[PASS] Gt.min() = {gt_min:.4f} >= {CFG.GT_DOMAIN_MIN}")
    assert rep["null_target_rows"] == 171
    print(f"[PASS] null-target rows = {rep['null_target_rows']} == 171")
    frac = rep["flagged_counts"]["any_flag_total"] / rep["rows_out"]
    assert frac < CFG.MAX_FLAGGED_FRACTION
    print(f"[PASS] total flagged = {rep['flagged_counts']['any_flag_total']} "
          f"({frac:.2%}) < {CFG.MAX_FLAGGED_FRACTION:.0%}")
    assert len(df) == len(raw) == rep["rows_in"]
    print(f"[PASS] row count preserved: {len(raw)} -> {len(df)}")
    assert not df.loc[df["Pmax"].isna(), "is_trainable"].any()
    print("[PASS] no null-target row is trainable")
    assert (df["is_trainable"] == (df["quality_flag"] == "")).all()
    print("[PASS] is_trainable == (quality_flag empty)")
    print(f"\nSaved: {CFG.CLEAN_PARQUET}\n       {CFG.CLEANING_REPORT_JSON}")


def checkpoint_2() -> None:
    """Section 14 CHECKPOINT 2: Task A comparison + stratified top-3 + leakage confirmation.

    Reads the cached results written by ``run_pipeline.py train-a`` (does not retrain).
    """
    from src.config import LEAKAGE_COLUMNS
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
        print("CV folds (validation month: n): "
              + ", ".join(f"{f['val_month']}:{f['n_val']}" for f in s["folds"]))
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
    print(f"LEAKAGE_COLUMNS = {sorted(LEAKAGE_COLUMNS)}")
    for fs in ("env_time", "env"):
        try:
            _, meta = load_model(f"conditional_{fs}")
        except FileNotFoundError:
            continue
        overlap = set(meta["features"]) & (LEAKAGE_COLUMNS | {CFG.TARGET})
        assert_no_leakage(meta["features"])
        assert not overlap
        print(f"[PASS] conditional_{fs} ({meta['model_name']}): persisted feature list "
              f"∩ (leakage ∪ target) = {overlap or '∅'}")


def checkpoint_3() -> None:
    """Section 14 CHECKPOINT 3: Task B comparison per horizon with the persistence verdict.

    Reads cached results written by ``run_pipeline.py train-b`` (does not retrain).
    """
    from src.config import LEAKAGE_COLUMNS
    from src.evaluate import comparison_table_md, persistence_verdict_md, result_from_dict, stratified_table_md
    from src.features import assert_no_leakage
    from src.models import RESULTS_DIR, load_model

    bar = "=" * 72
    verdicts = []
    for h in CFG.FORECAST_HORIZONS:
        path = RESULTS_DIR / f"forecast_h{h}.json"
        if not path.exists():
            print(f"[missing] {path} — run: python scripts/run_pipeline.py train-b")
            continue
        s = load_json(path)
        print(f"\n{bar}\nCHECKPOINT 3 - TASK B (forecast), horizon {h} min\n{bar}")
        print(f"origins: dev {s['n_dev']}, test {s['n_test']} on {s['n_test_days']} held-out days "
              f"(of {s['n_origins_total']} rows; rest fail the gap/day/flag mask)")
        rows = [{"name": r["name"], "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
                 "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
                 "secs": r["result"]["train_seconds"]} for r in s["runs"]]
        print("\n" + comparison_table_md(rows) + "\n")
        print(persistence_verdict_md(s))
        runs = s["runs"]
        top = sorted([r for r in runs if r["name"] != "persistence"], key=lambda r: r["result"]["mae"])[:3]
        top.append(next(r for r in runs if r["name"] == "persistence"))
        print(f"\nStratified test MAE (W), top 3 + persistence:\n")
        print(stratified_table_md([result_from_dict(r["result"]) for r in top], "mae"))
        c = s["conformal"]
        print(f"\npersisted (rule: {s['selection_rule']}): {s['selected_model']} | 90% conformal test "
              f"coverage {c['coverage']:.3f}, mean width {c['mean_width']:.2f} W")
        vp = s["vs_persistence"]
        beat_test = sorted(n for n, v in vp.items() if v["beats_on_test"])
        beat_cv = sorted(n for n, v in vp.items() if v["beats_on_cv"])
        verdicts.append((h, beat_test, beat_cv, vp, s["selected_model"]))

    print(f"\n{bar}\nVERDICT - DOES EACH MODEL BEAT PERSISTENCE?\n{bar}")
    for h, beat_test, beat_cv, vp, sel in verdicts:
        print(f"h={h:>2} min | beats persistence on test: {', '.join(beat_test) or 'NONE'}")
        print(f"         | beats persistence on CV  : {', '.join(beat_cv) or 'NONE'}")
        lose = sorted(n for n, v in vp.items() if not v["beats_on_test"])
        print(f"         | does NOT beat on test    : {', '.join(lose) or 'none'}")
        v = vp[sel]
        print(f"         | persisted model {sel}: skill {100 * v['test_skill_vs_persistence']:+.1f}% test, "
              f"{100 * v['cv_skill_vs_persistence']:+.1f}% CV, beats persistence in "
              f"{v['folds_beaten']}/{v['n_folds']} CV folds")

    print(f"\n{bar}\nLEAKAGE CHECK\n{bar}")
    for h in CFG.FORECAST_HORIZONS:
        try:
            _, meta = load_model(f"forecast_h{h}")
        except FileNotFoundError:
            continue
        assert_no_leakage(meta["features"])
        bad = set(meta["features"]) & (LEAKAGE_COLUMNS | {CFG.TARGET, "Gt"})
        assert not bad
        print(f"[PASS] forecast_h{h}: no leakage column, no raw Pmax, no Gt(t+h) among "
              f"{len(meta['features'])} features (Gt enters only as gt_lag0..30 / windows ending at t)")


def show_result(title: str, r) -> None:
    """Pretty-print a PredictionResult."""
    print(f"\n--- {title}")
    lo, hi = r.prediction_interval if r.prediction_interval else (float("nan"), float("nan"))
    print(f"  type={type(r).__name__} mode={r.mode.value} horizon={r.horizon_minutes} "
          f"model={r.model_name} v{r.model_version}")
    print(f"  predicted_pmax = {r.predicted_pmax:.2f} W   interval = [{lo:.2f}, {hi:.2f}]   "
          f"expected_mae = {r.expected_mae:.2f} W   regime = {r.regime}")
    print(f"  in_domain = {r.in_domain}   ood_reasons = {[x.value for x in r.ood_reasons]}")
    for n in r.notes:
        print(f"    · {n}")


def checkpoint_4() -> None:
    """Section 14 CHECKPOINT 4: all three prediction functions, including out-of-domain calls."""
    import math
    from datetime import datetime

    import pandas as pd

    from src.contracts import OODReason, PredictionResult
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
    run("in-domain, with timestamp (Gt=800, Tmod=50, Tamb=35, WS=2, 2010-06-15 12:00)",
        predict_conditional, 800, 50, 35, 2, timestamp=ts)
    run("in-domain, no timestamp (same values)", predict_conditional, 800, 50, 35, 2)
    r_low = run("OUT OF DOMAIN: Gt = 50", predict_conditional, 50, 25, 20, 1, timestamp=ts)
    r_high = run("OUT OF DOMAIN: Gt = 1500", predict_conditional, 1500, 60, 40, 2, timestamp=ts)
    run("OUT OF DOMAIN: Gt = 50, no timestamp (linear env model)", predict_conditional, 50, 25, 20, 1)
    run("OUT OF RANGE: Tmod = 95 C, WS = 15 m/s", predict_conditional, 700, 95, 40, 15, timestamp=ts)
    run("UNUSUAL COMBINATION: Gt = 1000 with module 5 C colder than 40 C air",
        predict_conditional, 1000, 35, 40, 1, timestamp=ts)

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
        if r is not None and len(tgt):
            print(f"    -> observed Pmax(t+h) = {tgt.iloc[0]:.0f} W, error {r.predicted_pmax - tgt.iloc[0]:+.2f} W; "
                  f"persistence would have said {hist[CFG.TARGET].iloc[-1]:.0f} W")
    run("INSUFFICIENT HISTORY: origin = first sample of the day", predict_forecast, day_rows.iloc[:1], 30)
    print("\n--- API misuse (allowed to raise): untrained horizon h=20")
    try:
        predict_forecast(hist, 20)
        print("  did not raise")
    except ValueError as exc:
        print(f"  ValueError (expected): {exc}")

    print(f"\n{bar}\nCHECKPOINT 4 - predict_historical\n{bar}")
    test_ts = day_rows.loc[day_rows[CFG.TIME_COL].dt.hour == 12, CFG.TIME_COL].iloc[0]
    run(f"held-out day {test_ts}", predict_historical, test_ts.to_pydatetime())
    train_ts = df.loc[~df[CFG.TIME_COL].dt.normalize().isin(_test_days()) & df["is_trainable"]
                      & (df[CFG.TIME_COL].dt.hour == 12), CFG.TIME_COL].iloc[100]
    run(f"training day {train_ts}", predict_historical, train_ts.to_pydatetime())
    null_ts = df.loc[df[CFG.TARGET].isna(), CFG.TIME_COL].iloc[0]
    run(f"null-target (outage) row {null_ts}", predict_historical, null_ts.to_pydatetime())

    print(f"\n{bar}\nASSERTIONS\n{bar}")
    raised = [t for t, r in results if isinstance(r, Exception)]
    assert not raised, raised
    print(f"[PASS] {len(results)} calls, none raised; all returned PredictionResult: "
          f"{all(isinstance(r, PredictionResult) for _, r in results)}")
    assert r_low.in_domain is False and OODReason.GT_BELOW_DOMAIN in r_low.ood_reasons
    print(f"[PASS] Gt=50   -> in_domain=False, reasons={[x.value for x in r_low.ood_reasons]}")
    assert r_high.in_domain is False and OODReason.GT_ABOVE_RANGE in r_high.ood_reasons
    print(f"[PASS] Gt=1500 -> in_domain=False, reasons={[x.value for x in r_high.ood_reasons]}")
    lo, hi = CFG.PMAX_BOUNDS
    finite = [r for _, r in results if math.isfinite(r.predicted_pmax)]
    assert all(lo <= r.predicted_pmax <= hi for r in finite) and len(finite) == len(results)
    print(f"[PASS] every prediction finite and within PMAX_BOUNDS {CFG.PMAX_BOUNDS}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=[1, 2, 3, 4])
    n = p.parse_args().n
    {1: checkpoint_1, 2: checkpoint_2, 3: checkpoint_3, 4: checkpoint_4}.get(n, lambda: (_ for _ in ()).throw(
        NotImplementedError(f"checkpoint {n} is implemented in a later phase")))()


if __name__ == "__main__":
    main()
