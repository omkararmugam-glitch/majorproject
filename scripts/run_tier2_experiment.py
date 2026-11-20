"""Task 4 — Tier 2 experiment: the conditional model on ERA5 reanalysis inputs vs on-site measurement.

Usage:
    python scripts/run_tier2_experiment.py [--model conditional_env_time]

Default model: the active time-aware conditional model (non-solar `conditional_env_time`, the one
predict_dayahead uses).
Writes artifacts/results/tier2.json (incl. the ERA5 bias-correction partition and the
neighbouring-grid sensitivity), adds a ``tier2`` block to that model's sidecar JSON (source of
day-ahead expected_mae; UNcorrected ERA5) and regenerates dayahead_extension.md and site_inference.md.
"""
import argparse

import _bootstrap  # noqa: F401

from src.predict import timed_conditional_model
from src.tier2 import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None)
    a = p.parse_args()
    name = a.model or timed_conditional_model()
    s = run(name)
    w = s["weather"]
    print(f"model {name}; module-temperature model {s['temp_model']}; rows scored: "
          f"{s['n_scored_rows_test']} test-day / {s['n_scored_rows_all']} all-day; "
          f"{s['n_excluded_era5_below_domain']} excluded (ERA5 Gt < 100)")
    for k in ("Gt_vs_instant", "Gt_vs_hour_mean", "ambient_temp", "wind_speed"):
        v = w[k]
        print(f"  {k:16s} MAE {v['mae']:7.2f}  bias {v['bias']:+7.2f}  r {v['r']:.3f}  (n={v['n']})")
    for setname, d in s["decomposition"].items():
        print(f"[{setname}] degradation factor {d['degradation_factor']:.2f}")
        for k, v in d.items():
            if isinstance(v, dict) and "mae" in v:
                inc = v.get("increment_mae")
                print(f"  {k:24s} MAE {v['mae']:6.2f}  nMAE {v['nmae_pct']:5.1f}%"
                      + (f"  (+{inc:.2f})" if inc is not None else ""))
    try:
        from src.extension_report import write_extension_report
        print("wrote", write_extension_report())
        from src.site_inference import write_report
        print("wrote", write_report())
    except ImportError:
        pass
