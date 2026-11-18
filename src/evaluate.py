"""Section 12.4 — metrics, mandatory stratified metrics, diagnostics, comparison tables.

``EvaluationResult.by_regime`` is a flat dict keyed ``"<dimension>:<stratum>"``
(dimensions: gt, temp, tod, ramp) -> ``{mae, rmse, r2, n}``; ``by_month`` is keyed by month.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG  # noqa: E402
from src.contracts import EvaluationResult  # noqa: E402
from src.utils import plotting as P  # noqa: E402

STRATA_DIMENSIONS: tuple[str, ...] = ("gt", "temp", "tod", "ramp")


# --------------------------------------------------------------------------- metrics
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return ``{mae, rmse, r2, n}`` (r2 is NaN when n < 2 or y is constant)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    n = len(y_true)
    if n == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "n": 0}
    err = y_pred - y_true
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1 - float((err ** 2).sum()) / ss_tot if n > 1 and ss_tot > 0 else float("nan")
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "r2": r2, "n": int(n)}


def mape(y_true: np.ndarray, y_pred: np.ndarray, min_y: float = CFG.MAPE_MIN_PMAX) -> float | None:
    """MAPE (%) on rows with ``y_true >= min_y`` only (it explodes near zero)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = y_true >= min_y
    return float(np.mean(np.abs(y_pred[m] - y_true[m]) / y_true[m]) * 100) if m.any() else None


def gt_regime_label(gt: pd.Series | np.ndarray) -> pd.Series:
    """Label irradiance regime by ``CFG.GT_REGIME_EDGES`` (e.g. ``"100-300"``, ``"900+"``)."""
    edges = list(CFG.GT_REGIME_EDGES)
    labels = [f"{int(a)}-{int(b)}" if np.isfinite(b) else f"{int(a)}+" for a, b in zip(edges[:-1], edges[1:])]
    gt = pd.Series(np.asarray(gt, float))
    lab = pd.cut(gt, bins=[-np.inf] + edges[1:], labels=labels, right=False).astype(str)
    lab[gt < edges[0]] = f"<{int(edges[0])}"
    return lab


def strata(ctx: pd.DataFrame, temp_edges: list[float] | None = None) -> dict[str, pd.Series]:
    """Return ``{dimension: label Series}`` for the stratified metric breakdowns."""
    ctx = ctx.reset_index(drop=True)
    if temp_edges is None:
        temp_edges = list(np.quantile(ctx["Temp_Mid_avg"], [0.25, 0.5, 0.75]))
    tb = [-np.inf] + temp_edges + [np.inf]
    tlabels = [f"Q{i + 1}" for i in range(4)]
    temp = pd.cut(ctx["Temp_Mid_avg"], bins=tb, labels=tlabels).astype(str)
    temp = temp + temp.map({f"Q{i + 1}": f" ({tb[i]:.0f}..{tb[i + 1]:.0f}C)" for i in range(4)})
    temp = temp.str.replace("-inf", "min").str.replace("inf", "max")
    a, b = CFG.TOD_EDGES_HOURS
    tod = pd.Series(np.select([ctx["hour"] < a, ctx["hour"] < b], ["morning", "midday"], "afternoon"))
    ramp = pd.Series(np.where(ctx["gt_ramp_30"].isna(), "unknown",
                              np.where(ctx["gt_ramp_30"] > CFG.RAMP_THRESHOLD_WM2, "ramping", "stable")))
    return {"gt": gt_regime_label(ctx["Gt"]), "temp": temp, "tod": tod, "ramp": ramp}


def evaluate(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, context: pd.DataFrame,
             fold_scores: list | None = None, train_seconds: float = 0.0,
             temp_edges: list[float] | None = None) -> EvaluationResult:
    """Compute overall and stratified metrics.

    Returns:
        ``EvaluationResult`` with MAE/RMSE/R2/MAPE overall, ``by_regime`` for every
        stratum dimension and ``by_month``.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    overall = regression_metrics(y_true, y_pred)
    by_regime: dict[str, dict] = {}
    for dim, lab in strata(context, temp_edges).items():
        for key in sorted(lab.unique()):
            m = (lab == key).to_numpy()
            by_regime[f"{dim}:{key}"] = regression_metrics(y_true[m], y_pred[m])
    months = context[CFG.TIME_COL].dt.month.to_numpy()
    by_month = {int(mo): regression_metrics(y_true[months == mo], y_pred[months == mo])
                for mo in np.unique(months)}
    return EvaluationResult(model_name=model_name, mae=overall["mae"], rmse=overall["rmse"],
                            r2=overall["r2"], mape=mape(y_true, y_pred), by_regime=by_regime,
                            by_month=by_month, fold_scores=list(fold_scores or []),
                            train_seconds=float(train_seconds), n_test=overall["n"])


# --------------------------------------------------------------------------- tables
def _fmt(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}"


def comparison_table_md(rows: list[dict]) -> str:
    """Markdown table from rows with keys name, cv_mae, cv_std, mae, rmse, r2, mape, secs.

    Rows are sorted by test MAE.
    """
    rows = sorted(rows, key=lambda r: r["mae"])
    best = rows[0]["mae"]
    out = ["| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | "
           "Test MAPE % (Pmax≥20 W) | Fit s |",
           "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(rows, 1):
        cv = f"{_fmt(r['cv_mae'])} ± {_fmt(r['cv_std'])}" if r.get("cv_mae") is not None else "-"
        gap = f"+{100 * (r['mae'] / best - 1):.1f}%" if i > 1 else "best"
        out.append(f"| {i} | {r['name']} | {cv} | {_fmt(r['mae'])} | {gap} | {_fmt(r['rmse'])} | "
                   f"{_fmt(r['r2'], 4)} | {_fmt(r['mape'])} | {_fmt(r.get('secs'), 1)} |")
    return "\n".join(out)


def stratified_table_md(results: list[EvaluationResult], metric: str = "mae") -> str:
    """Markdown table: one row per stratum, one column per model, values = ``metric`` (n shown)."""
    keys = list(results[0].by_regime.keys())
    order = {d: i for i, d in enumerate(STRATA_DIMENSIONS)}
    keys.sort(key=lambda k: (order.get(k.split(":")[0], 99), k))
    head = "| Stratum | n | " + " | ".join(r.model_name for r in results) + " |"
    sep = "|---|---:|" + "---:|" * len(results)
    lines = [head, sep]
    for k in keys:
        n = results[0].by_regime[k]["n"]
        vals = " | ".join(_fmt(r.by_regime.get(k, {}).get(metric)) for r in results)
        lines.append(f"| {k} | {n} | {vals} |")
    for mo in sorted(results[0].by_month):
        n = results[0].by_month[mo]["n"]
        vals = " | ".join(_fmt(r.by_month.get(mo, {}).get(metric)) for r in results)
        lines.append(f"| month:{mo:02d} | {n} | {vals} |")
    return "\n".join(lines)


def write_comparison_table(sections: list[str], path: Path = CFG.MODEL_COMPARISON_MD) -> Path:
    """Write the assembled markdown sections to ``path``. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- diagnostics
def plot_diagnostics(tag: str, y_true: np.ndarray, y_pred: np.ndarray, X: pd.DataFrame,
                     times: pd.Series, out_dir: Path = CFG.FIGURES_DIR) -> list[Path]:
    """Actual-vs-predicted, residuals vs each feature, residuals over time, error histogram.

    Returns:
        Paths of the saved figures.
    """
    P.apply_style()
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_pred - y_true
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=4, alpha=0.35, color=P.SERIES[0], linewidths=0)
    lim = [0, max(y_true.max(), y_pred.max()) * 1.03]
    ax.plot(lim, lim, color=P.INK_SECONDARY, lw=1.2, ls="--", label="1:1")
    ax.set(xlim=lim, ylim=lim, xlabel="Actual Pmax (W)", ylabel="Predicted Pmax (W)",
           title=f"Actual vs predicted — {tag}")
    ax.legend(loc="upper left")
    paths.append(P.save(fig, out_dir / f"diag_{tag}_actual_vs_pred.png"))

    cols = list(X.columns)
    ncol = 3
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        ax.scatter(X[c], resid, s=3, alpha=0.3, color=P.SERIES[0], linewidths=0)
        ax.axhline(0, color=P.INK_SECONDARY, lw=1)
        ax.set(xlabel=c, ylabel="Residual (W)")
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    fig.suptitle(f"Residuals (pred − actual) vs features — {tag}", x=0.01, ha="left")
    paths.append(P.save(fig, out_dir / f"diag_{tag}_residuals_vs_features.png"))

    fig, ax = plt.subplots(figsize=(11, 3.6))
    t = pd.to_datetime(pd.Series(times).to_numpy())
    ax.scatter(t, resid, s=3, alpha=0.3, color=P.SERIES[0], linewidths=0)
    daily = pd.Series(resid, index=t).groupby(t.normalize()).mean()
    ax.plot(daily.index, daily.values, color=P.SERIES[1], lw=2, marker="o", ms=3, label="daily mean residual")
    ax.axhline(0, color=P.INK_SECONDARY, lw=1)
    ax.set(ylabel="Residual (W)", title=f"Residuals over time (held-out days) — {tag}")
    ax.legend(loc="upper right")
    paths.append(P.save(fig, out_dir / f"diag_{tag}_residuals_over_time.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(resid, bins=80, color=P.SERIES[0], edgecolor=P.SURFACE, linewidth=0.5)
    ax.axvline(0, color=P.INK_SECONDARY, lw=1)
    ax.set(xlabel="Residual (W)", ylabel="Rows",
           title=f"Error distribution — {tag}  (MAE {np.abs(resid).mean():.2f} W)")
    paths.append(P.save(fig, out_dir / f"diag_{tag}_error_hist.png"))
    return paths


def plot_importance(tag: str, names: list[str], impurity: np.ndarray | None,
                    perm_mean: np.ndarray, perm_std: np.ndarray,
                    out_dir: Path = CFG.FIGURES_DIR) -> Path:
    """Side-by-side impurity and permutation importance bars. Returns the saved path."""
    P.apply_style()
    order = np.argsort(perm_mean)
    n = 2 if impurity is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 0.45 * len(names) + 1.5), squeeze=False)
    ax = axes[0, 0]
    ax.barh(np.array(names)[order], perm_mean[order], xerr=perm_std[order], color=P.SERIES[0],
            error_kw={"ecolor": P.INK_SECONDARY, "lw": 1})
    ax.set(xlabel="Increase in MAE when permuted (W)", title="Permutation importance (held-out days)")
    if impurity is not None:
        ax2 = axes[0, 1]
        ax2.barh(np.array(names)[order], np.asarray(impurity)[order], color=P.SERIES[2])
        ax2.set(xlabel="Share of split gain", title="Built-in (impurity/gain) importance")
    fig.suptitle(f"Feature importance — {tag}", x=0.01, ha="left")
    return P.save(fig, out_dir / f"diag_{tag}_importance.png")


# --------------------------------------------------------------------------- report assembly
def result_from_dict(d: dict) -> EvaluationResult:
    """Rebuild an ``EvaluationResult`` from JSON (restores integer month keys)."""
    d = dict(d)
    d["by_month"] = {int(k): v for k, v in d.get("by_month", {}).items()}
    return EvaluationResult(**d)


def conditional_section_md(summary: dict, top_n: int = 3) -> str:
    """Render one Task A results summary (from ``models.train_and_compare``) as markdown."""
    runs = summary["runs"]
    rows = [{"name": r["name"], "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
             "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
             "secs": r["result"]["train_seconds"]} for r in runs]
    by_test = sorted(runs, key=lambda r: r["result"]["mae"])
    top = [result_from_dict(r["result"]) for r in by_test[:top_n]]
    sm = summary["simple_model"]
    if sm["within_threshold"]:
        verdict = (f"**A simple model is competitive:** `{sm['best_simple_model']}` is within "
                   f"{sm['gap_pct']:.1f}% of the best (`{sm['best_model']}`) on test MAE.")
    else:
        verdict = (f"The best simple model (`{sm['best_simple_model']}`) is {sm['gap_pct']:.1f}% worse than "
                   f"the best (`{sm['best_model']}`) on test MAE (threshold for 'competitive': "
                   f"{sm['threshold_pct']:.0f}%).")
    c = summary["conformal"]
    folds = ", ".join(f"m{f['val_month']}(n={f['n_val']})" for f in summary["folds"])
    widths = ", ".join(f"{k}: ±{v:.2f} W" for k, v in c["half_width_by_regime"].items())
    lines = [
        f"## Task A — conditional mapping, feature set `{summary['feature_set']}`",
        f"Features ({len(summary['features'])}): `{', '.join(summary['features'])}`  ",
        f"Dev rows {summary['n_dev']}, test rows {summary['n_test']} on {summary['n_test_days']} held-out "
        f"days. {summary['test_note']}.  ",
        f"CV: month-blocked expanding window, validation months {folds}.  ",
        f"Selected for persistence (rule: {summary['selection_rule']}): **`{summary['selected_model']}`**. "
        f"Lowest test MAE: `{summary['best_on_test']}`.",
        "", comparison_table_md(rows), "", verdict, "",
        f"### Stratified test MAE (W) — top {top_n} by test MAE", "",
        "Temperature quartile edges come from the dev (training) data. Ramp = |ΔGt| over 30 min "
        f"> {CFG.RAMP_THRESHOLD_WM2:.0f} W/m²; `unknown` = t−30 min not observed.", "",
        stratified_table_md(top, "mae"), "",
        f"### Stratified test RMSE (W) — top {top_n}", "", stratified_table_md(top, "rmse"), "",
        f"### Prediction interval — `{summary['selected_model']}`",
        f"Split-conformal, α = {CFG.CONFORMAL_ALPHA}, half-widths from out-of-fold CV residuals per Gt "
        f"regime: {widths}. Empirical test coverage {c['coverage']:.3f} (target {c['target']:.2f}), "
        f"mean width {c['mean_width']:.2f} W.",
    ]
    return "\n".join(lines)


def persistence_verdict_md(summary: dict) -> str:
    """Per-model verdict against the persistence baseline for one horizon."""
    vp = summary["vs_persistence"]
    p = next(r for r in summary["runs"] if r["name"] == "persistence")
    lines = [f"Persistence baseline `Pmax(t+{summary['horizon_minutes']}) = Pmax(t)`: "
             f"test MAE **{p['result']['mae']:.2f} W**, CV MAE {p['cv_mae']:.2f} W.", "",
             "| Model | Test MAE | Skill vs persistence (test) | Beats persistence on test? | "
             "CV MAE | Skill (CV) | Folds beaten |",
             "|---|---:|---:|:---:|---:|---:|---:|"]
    for name, v in sorted(vp.items(), key=lambda kv: kv[1]["test_mae"]):
        lines.append(f"| {name} | {v['test_mae']:.2f} | {100 * v['test_skill_vs_persistence']:+.1f}% | "
                     f"{'YES' if v['beats_on_test'] else 'NO'} | {v['cv_mae']:.2f} | "
                     f"{100 * v['cv_skill_vs_persistence']:+.1f}% | {v['folds_beaten']}/{v['n_folds']} |")
    return "\n".join(lines)


def forecast_section_md(summary: dict, top_n: int = 3) -> str:
    """Render one Task B (forecast, single horizon) summary as markdown."""
    h = summary["horizon_minutes"]
    runs = summary["runs"]
    rows = [{"name": r["name"], "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
             "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
             "secs": r["result"]["train_seconds"]} for r in runs]
    by_test = sorted([r for r in runs if r["name"] != "persistence"], key=lambda r: r["result"]["mae"])
    shown = by_test[:top_n] + [next(r for r in runs if r["name"] == "persistence")]
    top = [result_from_dict(r["result"]) for r in shown]
    folds = ", ".join(f"m{f['val_month']}(n={f['n_val']})" for f in summary["folds"])
    c = summary["conformal"]
    widths = ", ".join(f"{k}: ±{v:.2f} W" for k, v in c["half_width_by_regime"].items())
    return "\n".join([
        f"## Task B — forecast, horizon {h} min",
        f"Origins surviving the gap/day/flag validity mask: {summary['n_dev'] + summary['n_test']} of "
        f"{summary['n_origins_total']} rows (dev {summary['n_dev']}, test {summary['n_test']} on "
        f"{summary['n_test_days']} held-out days).  ",
        f"Features ({len(summary['features'])}): `{', '.join(summary['features'])}`  ",
        f"CV validation months: {folds}.  ",
        f"Selected for persistence to disk (rule: {summary['selection_rule']}): "
        f"**`{summary['selected_model']}`**. Lowest test MAE: `{summary['best_on_test']}`.",
        "", comparison_table_md(rows), "", "### Against the persistence baseline", "",
        persistence_verdict_md(summary), "",
        f"### Stratified test MAE (W) — top {top_n} + persistence",
        "Gt regime, temperature and ramp are measured at the forecast origin t (known when the forecast "
        "is issued); month and time of day refer to the target time t+h.", "",
        stratified_table_md(top, "mae"), "",
        f"### Prediction interval — `{summary['selected_model']}`",
        f"Split-conformal α = {CFG.CONFORMAL_ALPHA}, Mondrian by origin Gt regime: {widths}. "
        f"Test coverage {c['coverage']:.3f} (target {c['target']:.2f}), mean width {c['mean_width']:.2f} W.",
    ])


def search_space_md(space: dict) -> str:
    """Render the hyper-parameter search space as a markdown table."""
    lines = ["## Hyper-parameter search space (light grid inside CV)", "", "| Model | Grid |", "|---|---|"]
    for name, grid in space.items():
        cells = "; ".join(p + " in {" + ", ".join(v) + "}" for p, v in grid.items())
        lines.append(f"| {name} | {cells or 'none'} |")
    return "\n".join(lines)


def write_model_comparison(results_dir: Path) -> Path:
    """Assemble ``model_comparison.md`` from every results JSON present. Returns the path."""
    from src.utils.io import load_json
    files = sorted(Path(results_dir).glob("conditional_*.json"),
                   key=lambda p: (p.stem != "conditional_env_time", p.stem))
    summaries = [load_json(p) for p in files]
    header = ["# Model comparison — Part A",
              "All models evaluated on identical splits. Metrics in watts unless stated. MAPE is computed "
              f"only on rows with Pmax ≥ {CFG.MAPE_MIN_PMAX:.0f} W because it explodes near zero. Pmax is "
              "recorded in whole watts, so MAE has an irreducible floor of ≈0.25 W. "
              "Validity domain: Gt ≥ 100 W/m²."]
    sections = header + [conditional_section_md(s) for s in summaries]
    fc_files = sorted(Path(results_dir).glob("forecast_h*.json"), key=lambda p: int(p.stem.split("_h")[1]))
    forecasts = [load_json(p) for p in fc_files]
    if forecasts:
        lines = ["## Task B summary — does anything beat persistence?", "",
                 "| Horizon | Persistence test MAE | Best model (test) | Best test MAE | Skill | "
                 "Models beating persistence on test |", "|---:|---:|---|---:|---:|---|"]
        for s in forecasts:
            vp = s["vs_persistence"]
            p_mae = next(r for r in s["runs"] if r["name"] == "persistence")["result"]["mae"]
            bname, b = min(vp.items(), key=lambda kv: kv[1]["test_mae"])
            beats = [n for n, v in vp.items() if v["beats_on_test"]]
            lines.append(f"| {s['horizon_minutes']} min | {p_mae:.2f} | {bname} | {b['test_mae']:.2f} | "
                         f"{100 * b['test_skill_vs_persistence']:+.1f}% | {', '.join(beats) or 'none'} |")
        sections.append("\n".join(lines))
        sections += [forecast_section_md(s) for s in forecasts]
    if summaries or forecasts:
        sections.append(search_space_md((summaries or forecasts)[0]["search_space"]))
        if forecasts:
            sections[-1] += "\n| persistence | none (no parameters; forecast only) |"
    return write_comparison_table(sections)
