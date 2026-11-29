"""Pipeline CLI: raw -> clean -> eda -> train (Task A) -> evaluate.

Usage:
    python scripts/run_pipeline.py clean [--no-cache]
    python scripts/run_pipeline.py eda
    python scripts/run_pipeline.py train-a [--feature-set env_time env]
    python scripts/run_pipeline.py train-b [--horizons 10 30 60] [--forecast-set lags_solar]
    python scripts/run_pipeline.py reconstruct   # 171 null-target rows -> data/processed/reconstructed_pmax.csv
    python scripts/run_pipeline.py physics       # PVWatts validation on 2010 -> physics metadata + comparison md
    python scripts/run_pipeline.py learning-curve  # 7 volumes x 4 seasonal starts -> artifacts/learning_curve.md
    python scripts/run_pipeline.py all
    python scripts/run_pipeline.py predict {conditional,forecast,historical} ...  (see predict -h)
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from src.clean import frozen_clean, frozen_limits, load_clean, save_clean
from src.config import CFG
from src.ingest import check_bundled_mapping, load_raw, prepare
from src.utils.io import load_json
from src.utils.logging_setup import get_logger
from src.validate import validate

log = get_logger("scripts.run_pipeline")


def stage_clean(use_cache: bool = True) -> None:
    """Ingest, check the detected mapping against the confirmed one, convert to canonical names,
    validate and clean; persist clean parquet (own column names), mapping and report JSON."""
    raw = load_raw(use_cache=use_cache)
    mapping = check_bundled_mapping(raw)         # detect_schema must reproduce the reviewed mapping
    df, _ = prepare(raw, mapping)                # canonical names + automatic leakage detection
    log.info("leakage detected: %s", {c: v["rules"] for c, v in mapping.leakage.items()})
    validate(df)
    df, report = frozen_clean(df, mapping, CFG.FROZEN_EVALUATION_SITE_ID)
    save_clean(df, report, mapping)


def stage_eda() -> None:
    """Produce every EDA figure and eda_findings.md from the cached clean data."""
    from src.contracts import CleaningReport
    from src.eda import run_eda
    report = CleaningReport(**load_json(CFG.CLEANING_REPORT_JSON))
    for p in run_eda(load_clean(), report):
        log.info("figure: %s", p)


def stage_train_a(feature_sets: list[str]) -> None:
    """Task A: train/compare all models per feature set, persist best, write comparison md."""
    from src.evaluate import write_model_comparison
    from src.models import RESULTS_DIR, train_and_compare
    df = load_clean()
    for fs in feature_sets:
        train_and_compare(df, "conditional", fs, site_id=CFG.FROZEN_EVALUATION_SITE_ID,
                          limits=frozen_limits(CFG.FROZEN_EVALUATION_SITE_ID))
    log.info("wrote %s", write_model_comparison(RESULTS_DIR))


def stage_train_b(horizons: list[int], feature_set: str = "lags") -> None:
    """Task B: one model comparison per forecast horizon (persistence baseline included).
    ``feature_set="lags_solar"`` trains the clear-sky-index variant as forecast_h{h}_solar."""
    from src.evaluate import write_model_comparison
    from src.models import RESULTS_DIR, train_and_compare
    df = load_clean()
    for h in horizons:
        train_and_compare(df, "forecast", feature_set=feature_set, horizon_minutes=h,
                          site_id=CFG.FROZEN_EVALUATION_SITE_ID, limits=frozen_limits(CFG.FROZEN_EVALUATION_SITE_ID))
    log.info("wrote %s", write_model_comparison(RESULTS_DIR))


def stage_physics() -> None:
    """Validate the PVWatts physics model on the 2010 record; store per-band errors; refresh the comparison."""
    from src.evaluate import write_model_comparison
    from src.models import RESULTS_DIR
    from src.physics_model import validate
    s = validate()
    log.info("physics test MAE %.2f W (trained %.2f W)", s["base"]["test"]["result"].mae,
             s["trained_reference"]["test_mae"])
    log.info("wrote %s", write_model_comparison(RESULTS_DIR))


def stage_learning_curve() -> None:
    """Task 3: learning curve against the fixed test set, physics as the zero-data anchor."""
    from src.learning_curve import FIG, MD, run
    lc = run()
    log.info("crossover (env_time, mean of 4 starts): %s days; wrote %s and %s",
             lc["feature_sets"]["env_time"]["crossover_mean_days"], MD, FIG)


def predict_cli(argv: list[str]) -> None:
    """Terminal sanity check of the Part B interface. Prints the PredictionResult as JSON.

    Examples:
        python scripts/run_pipeline.py predict conditional --gt 800 --temp 50 --tamb 35 --ws 2 [--time "2010-06-15 12:00"]
        python scripts/run_pipeline.py predict forecast --origin "2010-04-12 11:00" --horizon 30
        python scripts/run_pipeline.py predict historical --time "2010-04-12 12:00"
    """
    import dataclasses
    import json

    import pandas as pd

    from src.predict import predict_conditional, predict_forecast, predict_historical
    from src.utils.io import _default

    p = argparse.ArgumentParser(prog="run_pipeline.py predict", description=predict_cli.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["conditional", "forecast", "historical"])
    p.add_argument("--gt", type=float)
    p.add_argument("--temp", type=float, help="module temperature (°C)")
    p.add_argument("--tamb", type=float)
    p.add_argument("--ws", type=float)
    p.add_argument("--time", help="timestamp (conditional: optional; historical: required)")
    p.add_argument("--origin", help="forecast origin; history = cleaned data of that day up to origin")
    p.add_argument("--horizon", type=int, default=30)
    a = p.parse_args(argv)
    if a.mode == "conditional":
        r = predict_conditional(a.gt, a.temp, a.tamb, a.ws, pd.Timestamp(a.time) if a.time else None)
    elif a.mode == "forecast":
        o = pd.Timestamp(a.origin)
        df = load_clean()
        hist = df.loc[(df[CFG.TIME_COL].dt.normalize() == o.normalize()) & (df[CFG.TIME_COL] <= o)]
        r = predict_forecast(hist, a.horizon)
    else:
        r = predict_historical(pd.Timestamp(a.time).to_pydatetime())
    print(json.dumps(dataclasses.asdict(r), indent=2, default=_default, ensure_ascii=False))


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        predict_cli(sys.argv[2:])
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["clean", "eda", "train-a", "train-b", "reconstruct", "physics",
                                     "learning-curve", "all"])
    p.add_argument("--no-cache", action="store_true", help="re-read the Excel file")
    p.add_argument("--feature-set", nargs="+", default=["env_time", "env"],
                   help="also: env_solar env_time_solar (solar-geometry extension)")
    p.add_argument("--horizons", nargs="+", type=int, default=list(CFG.FORECAST_HORIZONS))
    p.add_argument("--forecast-set", default="lags", choices=["lags", "lags_solar"])
    args = p.parse_args()
    from src.registry import migrate_legacy
    migrate_legacy()                       # idempotent: pre-registry flat models -> artifacts/sites/<site>/
    if args.stage in ("clean", "all"):
        stage_clean(use_cache=not args.no_cache)
    if args.stage in ("eda", "all"):
        stage_eda()
    if args.stage in ("train-a", "all"):
        stage_train_a(args.feature_set)
    if args.stage in ("train-b", "all"):
        stage_train_b(args.horizons, args.forecast_set)
    if args.stage in ("reconstruct", "all"):
        from src.predict import reconstruct_null_targets
        reconstruct_null_targets()
    if args.stage in ("physics", "all"):
        stage_physics()
    if args.stage in ("learning-curve", "all"):
        stage_learning_curve()


if __name__ == "__main__":
    main()
