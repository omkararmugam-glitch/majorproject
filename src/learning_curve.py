"""Task 3 — learning curve: how much history does a new plant need?

The conditional model (the persisted configuration: same algorithm and hyper-parameters as the
selected ``conditional_<fs>``; CV is not re-run) is refitted on contiguous blocks of history of
increasing length and scored on the FIXED held-out test days (``splits.holdout_days``, the same
whole days sampled across all months used everywhere else). The physics model is the zero-data
anchor.

Design: a new plant accumulates data chronologically, so each training block is a contiguous run
of calendar days. To separate data VOLUME from SEASONAL coverage, every volume is repeated from four
start points (1 Jan, 1 Apr, 1 Jul, 1 Oct; the first dev day on/after each). The record is one year,
so a block that runs past 31 Dec continues from 1 Jan of the same record (the seasonal cycle is
what matters, not the year label). Test days are never in any training block.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

FIG = CFG.FIGURES_DIR / "learning_curve.png"
MD = CFG.MODELS_DIR.parent / "learning_curve.md"
VOLUME_LABEL = {7: "1 week", 14: "2 weeks", 30: "1 month", 61: "2 months", 91: "3 months",
                182: "6 months", 365: "1 year"}


def _block_mask(dates: pd.Series, start: pd.Timestamp, days: int) -> np.ndarray:
    """Calendar days [start, start + days) with wrap-around over the one-year record."""
    off = (dates.dt.dayofyear - start.dayofyear) % 365
    return (off < days).to_numpy()


def run(feature_sets: tuple[str, ...] = ("env_time", "env")) -> dict:
    from src.clean import load_clean
    from src.features import build_conditional_matrix
    from src.models import RESULTS_DIR, load_model
    from src.splits import assert_disjoint, holdout_days
    from src.utils.io import load_json, save_json

    df = load_clean()
    dev_idx, test_idx = holdout_days(df)
    phys = load_json(RESULTS_DIR / "physics_validation.json")
    physics_mae = phys["base"]["test"]["result"]["mae"]
    year = int(df[CFG.TIME_COL].dt.year.mode().iloc[0])
    out = {"physics_test_mae": physics_mae, "volumes_days": list(CFG.LEARNING_CURVE_DAYS),
           "start_months": list(CFG.LEARNING_CURVE_START_MONTHS), "feature_sets": {}}
    for fs in feature_sets:
        X, y, _ = build_conditional_matrix(df, fs)
        dev, test = X.index.intersection(dev_idx), X.index.intersection(test_idx)
        assert_disjoint(dev, test)
        est0, meta = load_model(f"conditional_{fs}")
        dates = df.loc[dev, CFG.TIME_COL].dt.normalize()
        dev_days = pd.DatetimeIndex(sorted(dates.unique()))
        rows = []
        for L in CFG.LEARNING_CURVE_DAYS:
            for m in CFG.LEARNING_CURVE_START_MONTHS:
                nominal = pd.Timestamp(year=year, month=m, day=1)
                start = dev_days[dev_days >= nominal][0]
                mask = _block_mask(dates, start, L)
                tr = dev[mask]
                n_days = int(dates[mask].nunique())
                est = clone(est0).fit(X.loc[tr], y.loc[tr])
                mae = float(np.mean(np.abs(est.predict(X.loc[test]) - y.loc[test].to_numpy())))
                rows.append({"days": L, "start_month": m, "start": start.date().isoformat(),
                             "n_days_with_data": n_days, "n_rows": int(len(tr)), "test_mae": mae})
                log.info("[%s] %3d days from %s: %d days of data, %d rows -> test MAE %.2f",
                         fs, L, start.date(), n_days, len(tr), mae)
        r = pd.DataFrame(rows)
        agg = r.groupby("days")["test_mae"].agg(["mean", "std", "min", "max"]).reset_index()
        beats_mean = agg.loc[agg["mean"] < physics_mae, "days"]
        beats_all = agg.loc[agg["max"] < physics_mae, "days"]
        out["feature_sets"][fs] = {
            "model": meta["model_name"], "full_data_test_mae": meta["test_metrics"]["mae"],
            "runs": rows, "summary": agg.to_dict(orient="records"),
            "crossover_mean_days": int(beats_mean.min()) if len(beats_mean) else None,
            "crossover_all_starts_days": int(beats_all.min()) if len(beats_all) else None,
            "n_test": int(len(test)), "n_test_days": int(df.loc[test, CFG.TIME_COL].dt.normalize().nunique())}
    save_json(out, RESULTS_DIR / "learning_curve.json")
    plot(out)
    write_md(out)
    return out


def expected_mae_for_days(n_days: int, feature_set: str = "env_time") -> dict | None:
    """Learning-curve lookup for a training volume: the nearest measured volume at or below ``n_days``."""
    from src.models import RESULTS_DIR
    from src.utils.io import load_json
    p = RESULTS_DIR / "learning_curve.json"
    if not p.exists():
        return None
    lc = load_json(p)
    s = {r["days"]: r for r in lc["feature_sets"][feature_set]["summary"]}
    vols = [d for d in sorted(s) if d <= n_days] or [min(s)]
    v = vols[-1]
    return {"volume_days": v, "label": VOLUME_LABEL.get(v, f"{v} days"), "mean": s[v]["mean"],
            "min": s[v]["min"], "max": s[v]["max"], "physics_test_mae": lc["physics_test_mae"],
            "beats_physics": s[v]["mean"] < lc["physics_test_mae"],
            "crossover_days": lc["feature_sets"][feature_set]["crossover_mean_days"]}


def plot(lc: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.utils import plotting as P

    P.apply_style()
    fs = "env_time"
    d = lc["feature_sets"][fs]
    runs = pd.DataFrame(d["runs"])
    agg = pd.DataFrame(d["summary"])
    fig, ax = plt.subplots(figsize=(9, 5.4))
    jitter = {m: f for m, f in zip(lc["start_months"], (0.94, 0.98, 1.02, 1.06))}
    for i, m in enumerate(lc["start_months"]):
        rr = runs[runs["start_month"] == m]
        ax.scatter(rr["days"] * jitter[m], rr["test_mae"], s=40, color=P.SERIES[i], edgecolor=P.SURFACE,
                   linewidths=1.5, zorder=3, label=f"start {calendar.month_abbr[m]}")
    ax.errorbar(agg["days"], agg["mean"], yerr=[agg["mean"] - agg["min"], agg["max"] - agg["mean"]],
                color=P.INK_PRIMARY, lw=2, capsize=4, marker="o", ms=6, zorder=4,
                label="mean of 4 starts (bars: min–max)")
    ax.axhline(lc["physics_test_mae"], color=P.CRITICAL, lw=1.5, ls="--")
    ax.text(400, lc["physics_test_mae"] + 0.12, f"physics model, zero data: {lc['physics_test_mae']:.2f} W",
            color=P.INK_PRIMARY, fontsize=9, ha="right", va="bottom")
    ax.axhline(d["full_data_test_mae"], color=P.INK_MUTED, lw=1, ls=":")
    ax.text(6.3, d["full_data_test_mae"] + 0.12, f"persisted model (full year): {d['full_data_test_mae']:.2f} W",
            color=P.INK_SECONDARY, fontsize=8.5, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(6, 450)
    ax.set_xticks(lc["volumes_days"], [VOLUME_LABEL[v] for v in lc["volumes_days"]])
    ax.minorticks_off()
    ax.set_ylim(0, max(runs["test_mae"].max(), lc["physics_test_mae"]) * 1.12)
    ax.set(xlabel="Contiguous history used for training (calendar days, log scale)",
           ylabel="Test MAE on fixed held-out days (W)",
           title=f"Learning curve — conditional model ({d['model']}, env_time) vs physics anchor")
    ax.legend(loc="upper right", fontsize=8.5)
    P.save(fig, FIG)


def write_md(lc: dict) -> None:
    phys = lc["physics_test_mae"]
    lines = ["# Learning curve — how much history does a new plant need?", "",
             "The conditional model was refitted on **contiguous** blocks of history of increasing length, each "
             "repeated from four seasonal start points (1 Jan, 1 Apr, 1 Jul, 1 Oct; first available day on or "
             "after). Every point is scored on the **same fixed test set**: the held-out whole days sampled "
             "across all months that every other result uses. The persisted algorithm and hyper-parameters "
             "are reused (no re-tuning per block). A block that runs past 31 Dec continues from 1 Jan (one-year "
             "record). July has few days of data, so a July-start block contains fewer days than its calendar length.",
             "", f"**Zero-data anchor: PVWatts physics model, test MAE {phys:.2f} W** (205 W capacity assumed, "
             "measured weather; see model_comparison.md).", "",
             "![learning curve](figures/learning_curve.png)", ""]
    for fs, d in lc["feature_sets"].items():
        agg = {r["days"]: r for r in d["summary"]}
        lines += [f"## `{fs}` ({d['model']}) — test MAE (W) on {d['n_test']} rows / {d['n_test_days']} held-out days", "",
                  "| History | Start Jan | Start Apr | Start Jul | Start Oct | Mean | Spread (max−min) | Beats physics? |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        runs = pd.DataFrame(d["runs"])
        for L in lc["volumes_days"]:
            rr = runs[runs["days"] == L].set_index("start_month")
            cells = " | ".join(f"{rr.loc[m, 'test_mae']:.2f} ({rr.loc[m, 'n_days_with_data']} d)"
                               for m in lc["start_months"])
            a = agg[L]
            verdict = "all 4 starts" if a["max"] < phys else ("on average" if a["mean"] < phys else
                                                              ("some starts" if a["min"] < phys else "no"))
            lines.append(f"| {VOLUME_LABEL[L]} | {cells} | **{a['mean']:.2f}** | {a['max'] - a['min']:.2f} | {verdict} |")
        cm, ca = d["crossover_mean_days"], d["crossover_all_starts_days"]
        lines += ["", f"Persisted model on the full dev set (with CV tuning): {d['full_data_test_mae']:.2f} W. "
                  "Cells show test MAE (days of data actually in the block).", ""]
        lines.append(f"**Crossover:** the trained model beats physics on average from **{VOLUME_LABEL.get(cm, cm)}** of "
                     f"history" + (f", and from every seasonal start from **{VOLUME_LABEL.get(ca, ca)}**."
                                   if ca else "; no volume beats it from every start.") if cm else
                     "**Crossover:** no volume tested beats the physics model on average.")
        lines.append("")
    d = lc["feature_sets"]["env_time"]
    agg = {r["days"]: r for r in d["summary"]}
    short = agg[min(agg)]
    lines += ["## Finding", "",
              f"- With one week of history the model averages {short['mean']:.2f} W "
              f"(range {short['min']:.2f}–{short['max']:.2f} W across start seasons) against {phys:.2f} W for "
              "physics. Below the crossover, a new plant is better served by the physics model.",
              "- The spread across start points is the seasonal-coverage effect: a short block from one season "
              "has never seen the temperatures of the others. It shrinks as the block covers more of the year.",
              "- Practical rule for commissioning: use the physics model from day one, and switch to a site model "
              "once the history passes the crossover. The training guard warns below "
              f"{CFG.WARN_TRAIN_DAYS} days; it refuses only when no irradiance regime keeps (1 - alpha) / alpha clean "
              "calibration rows (src.quality.training_signal).",
              "- Caveat: one site, one year, one module. The curve shows how fast this model learns this plant; "
              "other plants and climates will differ in level, not in the qualitative shape."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
