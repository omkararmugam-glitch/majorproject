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


def half_widths_text(c: dict) -> str:
    """Per-regime half-widths; a regime without a valid interval says so, with its clean calibration count."""
    n = c.get("calibration_rows_by_regime") or {}
    return ", ".join(f"{k}: ±{v:.2f} W" if v is not None else
                     f"{k}: no valid interval ({n.get(k, 0)} clean calibration rows, needs "
                     f"{c.get('min_calibration_rows', '(1 - alpha) / alpha')})"
                     for k, v in c["half_width_by_regime"].items())


def coverage_text(c: dict, head: str) -> str:
    if c.get("coverage") is None:
        return f"{head}: not measurable (no regime has a valid interval)."
    out = f"{head} {c['coverage']:.3f} (target {c['target']:.2f}), mean width {c['mean_width']:.2f} W."
    if c.get("rows_without_valid_interval"):
        out += f" {c['rows_without_valid_interval']} test rows fall in a regime without a valid interval (not scored)."
    return out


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
    from src.schema import IRRADIANCE, MODULE_TEMP
    ctx = ctx.reset_index(drop=True)
    out: dict[str, pd.Series] = {"gt": gt_regime_label(ctx[IRRADIANCE])}
    if MODULE_TEMP in ctx.columns:          # temperature strata only when the dataset has module temperature
        if temp_edges is None:
            temp_edges = list(np.nanquantile(ctx[MODULE_TEMP], [0.25, 0.5, 0.75]))   # a null is not an edge
        tb = [-np.inf] + temp_edges + [np.inf]
        tlabels = [f"Q{i + 1}" for i in range(4)]
        temp = pd.cut(ctx[MODULE_TEMP], bins=tb, labels=tlabels).astype(str)
        temp = temp + temp.map({f"Q{i + 1}": f" ({tb[i]:.0f}..{tb[i + 1]:.0f}C)" for i in range(4)})
        out["temp"] = temp.str.replace("-inf", "min").str.replace("inf", "max")
    a, b = CFG.TOD_EDGES_HOURS
    tod = pd.Series(np.select([ctx["hour"] < a, ctx["hour"] < b], ["morning", "midday"], "afternoon"))
    ramp = pd.Series(np.where(ctx["gt_ramp_30"].isna(), "unknown",
                              np.where(ctx["gt_ramp_30"] > CFG.RAMP_THRESHOLD_WM2, "ramping", "stable")))
    return {**out, "tod": tod, "ramp": ramp}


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


PHYSICS_LABEL = "pvwatts_physics *(baseline, no training)*"


def _physics_test(physics: dict | None, n_test: int) -> EvaluationResult | None:
    """The physics model's EvaluationResult on the same held-out rows (None if not comparable)."""
    if not physics:
        return None
    res = result_from_dict(physics["base"]["test"]["result"])
    return res if res.n_test == n_test else None


def conditional_section_md(summary: dict, top_n: int = 3, physics: dict | None = None) -> str:
    """Render one Task 1 (PV performance model) results summary (from ``models.train_and_compare``) as markdown.

    ``physics``: the physics validation summary; when it was scored on the same test rows it is
    added as a baseline row (no CV: it is never trained) and as a column of the stratified table.
    """
    runs = summary["runs"]
    rows = [{"name": r["name"], "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
             "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
             "secs": r["result"]["train_seconds"]} for r in runs]
    by_test = sorted(runs, key=lambda r: r["result"]["mae"])
    top = [result_from_dict(r["result"]) for r in by_test[:top_n]]
    ph = _physics_test(physics, summary["n_test"])
    if ph is not None:
        rows.append({"name": PHYSICS_LABEL, "cv_mae": None, "cv_std": None, "mae": ph.mae, "rmse": ph.rmse,
                     "r2": ph.r2, "mape": ph.mape, "secs": 0.0})
        top = top + [EvaluationResult(**{**ph.__dict__, "model_name": "pvwatts_physics"})]
    sm = summary["simple_model"]
    if sm["within_threshold"]:
        verdict = (f"**A simple model is competitive:** `{sm['best_simple_model']}` is within "
                   f"{sm['gap_pct']:.1f}% of the best (`{sm['best_model']}`) on test MAE.")
    else:
        verdict = (f"The best simple model (`{sm['best_simple_model']}`) is {sm['gap_pct']:.1f}% worse than "
                   f"the best (`{sm['best_model']}`) on test MAE (threshold for 'competitive': "
                   f"{sm['threshold_pct']:.0f}%).")
    c = summary["conformal"]
    folds = ", ".join(f"{f.get('label', 'm%s' % f.get('val_month'))}(n={f['n_val']})" for f in summary["folds"])
    widths = half_widths_text(c)
    scheme = summary.get("cv_scheme", "expanding_window")
    cv_line = (f"CV: day-blocked {len(summary['folds'])}-fold (whole days, stratified by month), folds {folds}.  "
               if scheme == "day_blocked_kfold" else
               f"CV: month-blocked expanding window, validation months {folds}.  ")
    lines = [
        f"## Task A — conditional mapping, feature set `{summary['feature_set']}`",
        f"Features ({len(summary['features'])}): `{', '.join(summary['features'])}`  ",
        f"Dev rows {summary['n_dev']}, test rows {summary['n_test']} on {summary['n_test_days']} held-out "
        f"days. {summary['test_note']}.  ",
        cv_line,
        f"Selected for persistence (rule: {summary['selection_rule']}): **`{summary['selected_model']}`**. "
        f"Lowest test MAE: `{summary['best_on_test']}`.",
        "", comparison_table_md(rows), "", verdict, "",
        f"### Stratified test MAE (W) — top {top_n} by test MAE"
        + (" + the physics baseline" if ph is not None else ""), "",
        "Temperature quartile edges come from the dev (training) data. Ramp = |ΔGt| over 30 min "
        f"> {CFG.RAMP_THRESHOLD_WM2:.0f} W/m²; `unknown` = t−30 min not observed.", "",
        stratified_table_md(top, "mae"), "",
        f"### Stratified test RMSE (W) — top {top_n}", "", stratified_table_md(top, "rmse"), "",
        f"### Prediction interval — `{summary['selected_model']}`",
        f"Split-conformal, α = {CFG.CONFORMAL_ALPHA}, half-widths from out-of-fold CV residuals per Gt "
        f"regime: {widths}. {coverage_text(c, 'Empirical test coverage')}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- censoring
def censoring_diagnostic(df: pd.DataFrame, horizon_minutes: int) -> dict:
    """Target-side censoring check for one forecast horizon.

    Candidates are origins t whose full lag window is valid (same filter as the
    forecast set). They are split by whether the target timestamp t+h EXISTS in
    the file. Because the file is pre-filtered at Gt >= 100 W/m^2, an absent
    target may be a sub-threshold dip; if absent-target origins show stronger
    falling irradiance over the preceding 20 min, the censoring is informative.

    Returns:
        Per-group n, mean/median dGt and dPmax over [t-20, t], share falling, and a
        one-sided Mann-Whitney p-value (absent < exists) for dGt.
    """
    from scipy.stats import mannwhitneyu
    from src.features import forecast_features

    X, valid = forecast_features(df, horizon_minutes)
    t = df[CFG.TIME_COL]
    tgt = t + pd.Timedelta(minutes=horizon_minutes)
    exists = tgt.isin(set(t))
    last_obs = t.groupby(t.dt.normalize()).transform("max")
    dgt = X["gt_lag0"] - X["gt_lag20"]
    dp = X["pmax_lag0"] - X["pmax_lag20"]
    groups = {"target_exists": exists, "target_absent": ~exists,
              "absent_within_day": ~exists & (tgt <= last_obs),
              "absent_after_last_obs_of_day": ~exists & (tgt > last_obs)}
    out: dict = {"horizon_minutes": horizon_minutes, "n_candidates": int(valid.sum()),
                 "window": "dGt = Gt(t) - Gt(t-20 min); dPmax = Pmax(t) - Pmax(t-20 min)", "groups": {}}
    for name, g in groups.items():
        m = valid & g
        out["groups"][name] = {
            "n": int(m.sum()),
            "dgt_mean": float(dgt[m].mean()) if m.any() else None,
            "dgt_median": float(dgt[m].median()) if m.any() else None,
            "dpmax_mean": float(dp[m].mean()) if m.any() else None,
            "dpmax_median": float(dp[m].median()) if m.any() else None,
            "share_gt_falling": float((dgt[m] < 0).mean()) if m.any() else None,
        }
    a, e = dgt[valid & ~exists], dgt[valid & exists]
    out["mannwhitney_p_absent_falls_more"] = (
        float(mannwhitneyu(a, e, alternative="less").pvalue) if len(a) and len(e) else None)
    ge, ga = out["groups"]["target_exists"], out["groups"]["target_absent"]
    out["absent_group_falls_faster"] = bool(ga["n"] and ga["dgt_mean"] < ge["dgt_mean"])
    return out


# --------------------------------------------------------------------------- forecast report
CSI = "csi_persistence"
SIMPLE_BASELINES = ("persistence", CSI, "climatology")
ALL_BASELINES = ("mean",) + SIMPLE_BASELINES
REF_BASELINES = SIMPLE_BASELINES          # kept for callers: the three reported baselines
BASELINE_LABEL = {"persistence": "plain persistence", CSI: "clear-sky-index persistence",
                  "climatology": "climatology", "mean": "mean"}


def _csi_quantile(summary: dict) -> str:
    q = summary["baseline_diagnostics"][CSI]["best_params"].get("quantile", "?")
    return f"{100 * float(q):.0f}th" if q != "?" else q


def persistence_verdict_md(summary: dict) -> str:
    """Per-model skill against the BEST simple baseline at this horizon (named), plus each baseline."""
    vb = summary["vs_baselines"]
    runs = {r["name"]: r for r in summary["runs"]}
    h = summary["horizon_minutes"]
    ref = summary["baseline_diagnostics"]["reference_baseline_test"]
    ref_cv = summary["baseline_diagnostics"]["reference_baseline_cv"]
    maes = ", ".join(f"{BASELINE_LABEL[b]} {runs[b]['result']['mae']:.2f} W (CV {runs[b]['cv_mae']:.2f})"
                     for b in SIMPLE_BASELINES)
    lines = [f"Simple baselines at {h} min — test MAE: {maes}. Clear-sky-index persistence uses the "
             f"{_csi_quantile(summary)}-percentile envelope (chosen by CV). "
             f"**Reference for skill = best simple baseline on test: {BASELINE_LABEL[ref]}** "
             f"(best in CV: {BASELINE_LABEL[ref_cv]}). Skill = 1 − MAE_model / MAE_reference.", "",
             f"| Model | Test MAE | **Skill vs {BASELINE_LABEL[ref]} (test)** | Beats it? | "
             f"Skill vs {BASELINE_LABEL[ref_cv]} (CV) | Folds beaten (CV) | vs plain | vs CSI | vs climatology |",
             "|---|---:|---:|:---:|---:|---:|---:|---:|---:|"]

    def sk(v: dict, b: str) -> str:
        return "—" if f"vs_{b}" not in v else f"{100 * v[f'vs_{b}']['test_skill']:+.1f}%"

    for name, v in sorted(vb.items(), key=lambda kv: kv[1]["test_mae"]):
        if name == ref:
            continue
        t, c = v["vs_best_test"], v["vs_best_cv"]
        tag = " *(baseline)*" if v["is_baseline"] else ""
        cv_cell = "—" if c is None else f"{100 * c['cv_skill']:+.1f}%"
        folds = "—" if c is None else f"{c['folds_beaten']}/{c['n_folds']}"
        lines.append(f"| {name}{tag} | {v['test_mae']:.2f} | **{100 * t['test_skill']:+.1f}%** | "
                     f"{'YES' if t['beats_on_test'] else 'NO'} | {cv_cell} | {folds} | "
                     f"{sk(v, 'persistence')} | {sk(v, CSI)} | {sk(v, 'climatology')} |")
    return "\n".join(lines)


def baseline_diagnostics_md(summary: dict) -> str:
    """Per-fold envelope provenance and the clear-sky-index denominator fallback count."""
    d = summary["baseline_diagnostics"][CSI]
    grid = "; ".join(f"q={g['params'].get('quantile')}: CV MAE {g['cv_mae']:.2f}" for g in d["grid_scores"])
    lines = ["Envelope E(tod, month) = high quantile of Pmax per (10-min time-of-day, month) cell, smoothed by a "
             "centred rolling median over 3 adjacent bins, re-fitted inside every CV fold from that fold's "
             "training rows only, and on all dev days for the test score. "
             f"Quantile search: {grid} → kept q = {d['best_params'].get('quantile')}.", "",
             "*Caveat on CV vs test:* a CV validation month never appears in its training months, so its envelope "
             "is borrowed from the nearest training month. This mirrors a genuine cold start, where the baseline "
             "would also lack the upcoming month's profile, so both model and baseline are handicapped — though "
             "the profile likely degrades more. Lead with the test-set skill; read the CV absolute errors as the "
             "cold-start estimate.", "",
             f"| Fold training months | rows | denominator < {CFG.CLIM_MIN_DENOMINATOR_W:g} W → plain persistence | "
             "target-envelope cells: exact / nearest-month / pooled / missing |", "|---|---:|---:|---|"]
    folds = d["cv_diagnostics"] + [{**d["test_diagnostics"], "train_months": "all dev days (test score)"}]
    for f in folds:
        c = f["lookup_numerator"]
        tm = f["train_months"]
        tm = tm if isinstance(tm, str) else f"{tm[0]}–{tm[-1]}"
        lines.append(f"| {tm} | {f['n']} | {f['denominator_fallback_to_persistence']} | "
                     f"{c['exact_cell']} / {c['nearest_month']} / {c['pooled_tod']} / {c['missing']} |")
    tot_cv = sum(f["denominator_fallback_to_persistence"] for f in d["cv_diagnostics"])
    n_cv = sum(f["n"] for f in d["cv_diagnostics"])
    lines += ["", f"Denominator fallbacks to plain persistence: {tot_cv} of {n_cv} CV predictions, "
                  f"{d['test_diagnostics']['denominator_fallback_to_persistence']} of "
                  f"{d['test_diagnostics']['n']} test predictions."]
    return "\n".join(lines)


def censoring_md(c: dict) -> str:
    """Table of the target-side censoring diagnostic for one horizon."""
    lines = [f"| h = {c['horizon_minutes']} min | n | mean dGt (W/m²) | median dGt | share Gt falling | "
             "mean dPmax (W) | median dPmax |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, g in c["groups"].items():
        if not g["n"]:
            lines.append(f"| {name} | 0 | - | - | - | - | - |")
            continue
        lines.append(f"| {name} | {g['n']} | {g['dgt_mean']:+.1f} | {g['dgt_median']:+.1f} | "
                     f"{100 * g['share_gt_falling']:.0f}% | {g['dpmax_mean']:+.1f} | {g['dpmax_median']:+.1f} |")
    p = c["mannwhitney_p_absent_falls_more"]
    lines.append("")
    lines.append(f"One-sided Mann–Whitney test (absent-target dGt < existing-target dGt): p = {p:.2g}."
                 if p is not None else "Mann–Whitney test not computable.")
    return "\n".join(lines)


def forecast_section_md(summary: dict, top_n: int = 3) -> str:
    """Render one Task 2 (PV power forecast, single horizon) summary as markdown."""
    h = summary["horizon_minutes"]
    runs = summary["runs"]
    rows = [{"name": r["name"] + (" *(baseline)*" if r["name"] in ALL_BASELINES else ""),
             "cv_mae": r["cv_mae"], "cv_std": r["cv_std"], "mae": r["result"]["mae"],
             "rmse": r["result"]["rmse"], "r2": r["result"]["r2"], "mape": r["result"]["mape"],
             "secs": r["result"]["train_seconds"]} for r in runs]
    fitted = sorted([r for r in runs if r["name"] not in ALL_BASELINES], key=lambda r: r["result"]["mae"])
    shown = fitted[:top_n] + [next(r for r in runs if r["name"] == b) for b in SIMPLE_BASELINES]
    top = [result_from_dict(r["result"]) for r in shown]
    folds = ", ".join(f"m{f['val_month']}(n={f['n_val']})" for f in summary["folds"])
    c = summary["conformal"]
    widths = half_widths_text(c)
    return "\n".join([
        f"## Task B — forecast, horizon {h} min",
        f"Origins surviving the gap/day/flag validity mask: {summary['n_dev'] + summary['n_test']} of "
        f"{summary['n_origins_total']} rows (dev {summary['n_dev']}, test {summary['n_test']} on "
        f"{summary['n_test_days']} held-out days).  ",
        f"Features ({len(summary['features'])}): `{', '.join(summary['features'])}`  ",
        f"CV validation months: {folds}.  ",
        f"Selected for persistence to disk (rule: {summary['selection_rule']}; pool: "
        f"{summary['selection_pool']}): **`{summary['selected_model']}`**. "
        f"Lowest test MAE among fitted models: `{fitted[0]['name']}`.",
        "", comparison_table_md(rows), "", "### Skill against the best simple baseline", "",
        persistence_verdict_md(summary), "", "### Clear-sky-index baseline provenance", "",
        baseline_diagnostics_md(summary), "",
        f"### Stratified test MAE (W) — top {top_n} fitted models + the three simple baselines",
        "Gt regime, temperature and ramp are measured at the forecast origin t (known when the forecast "
        "is issued); month and time of day refer to the target time t+h.", "",
        stratified_table_md(top, "mae"), "",
        f"### Prediction interval — `{summary['selected_model']}`",
        f"Split-conformal α = {CFG.CONFORMAL_ALPHA}, Mondrian by origin Gt regime: {widths}. "
        + coverage_text(c, "Test coverage"),
    ])


def forecast_summary_md(forecasts: list[dict]) -> str:
    """Headline table: skill against the best simple baseline at each horizon, reference named."""
    lines = ["## Task B summary — skill against the best simple baseline (headline)", "",
             "Three simple baselines are scored on every horizon: plain persistence, clear-sky-index (CSI) "
             "persistence with an empirical clear-sky envelope, and climatology. Skill is measured against "
             "**whichever of the three has the lowest test MAE at that horizon**, named in the table. Test-set "
             "skill leads; CV absolute errors are the cold-start estimate (see the CV caveat in each section).", "",
             "| Horizon | Plain persist. MAE | CSI persist. MAE (envelope q) | Climatology MAE | "
             "**Reference baseline** | Persisted model | Model MAE | **Skill vs reference** | "
             "Best fitted on test | its skill vs reference |",
             "|---:|---:|---:|---:|---|---|---:|---:|---|---:|"]
    for s in forecasts:
        vb = s["vs_baselines"]
        mae = {n: v["test_mae"] for n, v in vb.items()}
        ref = s["baseline_diagnostics"]["reference_baseline_test"]
        sel = vb[s["selected_model"]]
        best = min((n for n, v in vb.items() if not v["is_baseline"]), key=lambda n: vb[n]["test_mae"])
        lines.append(f"| {s['horizon_minutes']} min | {mae['persistence']:.2f} | {mae[CSI]:.2f} "
                     f"({_csi_quantile(s)}) | {mae['climatology']:.2f} | **{BASELINE_LABEL[ref]}** | "
                     f"{s['selected_model']} | {sel['test_mae']:.2f} | "
                     f"**{100 * sel['vs_best_test']['test_skill']:+.1f}%** | {best} | "
                     f"{100 * vb[best]['vs_best_test']['test_skill']:+.1f}% |")
    return "\n".join(lines)


def limitations_md(forecasts: list[dict]) -> str:
    """Censoring limitation paragraph, driven by the computed diagnostic."""
    informative = any(s["censoring"]["absent_group_falls_faster"] for s in forecasts)
    sents = []
    for s in forecasts:
        c = s["censoring"]
        e, a = c["groups"]["target_exists"], c["groups"]["target_absent"]
        sents.append(f"at {c['horizon_minutes']} min, {a['n']} of {c['n_candidates']} valid origins have no "
                     f"target row (mean dGt over the previous 20 min {a['dgt_mean']:+.1f} W/m² versus "
                     f"{e['dgt_mean']:+.1f} W/m² when the target exists; Gt falling in "
                     f"{100 * a['share_gt_falling']:.0f}% versus {100 * e['share_gt_falling']:.0f}% of cases; "
                     f"mean dPmax {a['dpmax_mean']:+.1f} versus {e['dpmax_mean']:+.1f} W)")
    body = ("The source file only contains samples with Gt ≥ 100 W/m², so a forecast origin whose target "
            "time t+h is missing cannot be scored. In this data, " + "; ".join(sents) + ". ")
    if informative:
        split = "; ".join(
            f"{s['horizon_minutes']} min: {s['censoring']['groups']['absent_after_last_obs_of_day']['n']} after the "
            f"day's last observation (Gt falling in "
            f"{100 * s['censoring']['groups']['absent_after_last_obs_of_day']['share_gt_falling']:.0f}%), "
            f"{s['censoring']['groups']['absent_within_day']['n']} inside the day (Gt falling in "
            f"{100 * s['censoring']['groups']['absent_within_day']['share_gt_falling']:.0f}%)"
            for s in forecasts)
        body += ("Irradiance was falling faster before absent targets, so the censoring is **not random**. "
                 f"Splitting the absent targets ({split}) shows that the effect is concentrated at the **end of "
                 "the day**: the target falls after the last sample of the day, i.e. into the late-afternoon "
                 "decline below 100 W/m². Absent targets inside the day show no excess of falling irradiance, so "
                 "they look like ordinary gaps rather than cloud-driven dips. The excluded cases are therefore "
                 "disproportionately end-of-day ramp-downs. ")
    else:
        body += "No systematic difference in the preceding ramps was found. "
    body += ("Absolute forecast MAE/RMSE are therefore **optimistic** relative to real operation, which would "
             "also have to forecast those ramp-downs. The **comparison against the baselines remains fair**: "
             "plain persistence, clear-sky-index persistence and climatology are scored on exactly the same "
             "censored set "
             "as every fitted model.")
    parts = ["## Limitation — target-side censoring makes absolute forecast metrics optimistic", "", body]
    for s in forecasts:
        parts += ["", censoring_md(s["censoring"])]
    return "\n".join(parts)


def physics_section_md(p: dict) -> str:
    """The PVWatts physics baseline: validation on the 2010 record with measured weather."""
    b = p["base"]
    t, a = result_from_dict(b["test"]["result"]), result_from_dict(b["all"]["result"])
    ref = p["trained_reference"]
    gap = t.mae - ref["test_mae"]
    sens = "; ".join(f"{k} capacity ({v['rated_capacity_w']:.1f} W): test MAE {v['test']['result']['mae']:.2f} W, "
                     f"bias {v['test']['bias']:+.2f} W" for k, v in p["sensitivity"].items())
    rel = p["reliability_by_band"]
    lines = [
        "## Physics baseline — PVWatts, zero training data",
        f"pvlib {p['pvlib_version']} model chain: measured Gt (already plane-of-array, so no transposition) -> "
        f"Faiman cell temperature from Gt, Tamb, WS -> `pvwatts_dc` with temperature coefficient "
        f"{p['temp_coefficient']}/°C. Nothing is fitted to the data.  ",
        f"**Assumption: rated capacity {p['rated_capacity_w']:.0f} W** — {p['capacity_assumption']}.  ",
        f"Rows: {p['rows']}.", "",
        "| Rows | n | MAE | RMSE | R² | nMAE | Bias (pred − measured) |", "|---|---:|---:|---:|---:|---:|---:|",
        f"| held-out test days | {t.n_test} | {t.mae:.2f} | {t.rmse:.2f} | {t.r2:.4f} | {b['test']['nmae_pct']:.1f} % | "
        f"{b['test']['bias']:+.2f} |",
        f"| all 2010 trainable rows | {a.n_test} | {a.mae:.2f} | {a.rmse:.2f} | {a.r2:.4f} | {b['all']['nmae_pct']:.1f} % | "
        f"{b['all']['bias']:+.2f} |", "",
        f"**Against the trained model:** physics test MAE {t.mae:.2f} W vs {ref['test_mae']:.2f} W for "
        f"{ref['model']} on the same held-out rows: **{gap:+.2f} W ({100 * gap / ref['test_mae']:+.0f} %) worse**. "
        "That is the expected cost of using no site data; it is what a plant with no history can get on day one.", "",
        f"**Capacity sensitivity (±10 %):** {sens}. Diagnostic only (uses the measured data): the least-squares "
        f"capacity that best fits the record is {p['diagnostic_implied_capacity_w']:.0f} W; with the measured "
        f"module temperature instead of the Faiman estimate the MAE is "
        f"{p['diagnostic_measured_module_temp']['mae']:.2f} W.", "",
        "Per-band error stored in the physics metadata (source of `expected_mae` for physics predictions; all "
        "2010 rows, measured weather):", "",
        "| Gt band | n | MAE | 90 % abs error |", "|---|---:|---:|---:|",
        *[f"| {k} | {v['n']} | {v['mae']:.2f} | {v['q90_abs_error']:.2f} |" for k, v in rel.items()], "",
        "### Stratified test MAE (W) — physics", "", stratified_table_md([t], "mae"),
    ]
    return "\n".join(lines)


def baselines_md(physics: dict | None, forecasts: list[dict]) -> str:
    """All simple baselines side by side (physics: conditional test rows; others: per forecast horizon)."""
    lines = ["## Baselines at a glance", "",
             "Physics is a *conditional* baseline (it needs the weather at the target time), scored on the Task A "
             "test rows; persistence, clear-sky-index persistence and climatology are *forecast* baselines scored "
             "per horizon. None of them is ever eligible for model selection.", "",
             "| Baseline | Needs | Task / horizon | Test MAE (W) |", "|---|---|---|---:|"]
    if physics:
        lines.append(f"| PVWatts physics | site specs + concurrent weather | conditional | "
                     f"{physics['base']['test']['result']['mae']:.2f} |")
    for s in forecasts:
        for name in SIMPLE_BASELINES:
            v = s["vs_baselines"].get(name)
            if v:
                lines.append(f"| {BASELINE_LABEL.get(name, name)} | history | forecast {s['horizon_minutes']} min | "
                             f"{v['test_mae']:.2f} |")
    return "\n".join(lines)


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
    pp = Path(results_dir) / "physics_validation.json"
    physics = load_json(pp) if pp.exists() else None
    sections = header + [conditional_section_md(s, physics=physics) for s in summaries]
    if physics:
        sections.append(physics_section_md(physics))
    fc_files = sorted((p for p in Path(results_dir).glob("forecast_h*.json") if p.stem.split("_h")[1].isdigit()),
                      key=lambda p: int(p.stem.split("_h")[1]))    # *_solar variants: dayahead_extension.md
    forecasts = [load_json(p) for p in fc_files]
    if physics or forecasts:
        sections.append(baselines_md(physics, forecasts))
    if forecasts:
        sections.append(forecast_summary_md(forecasts))
        sections.append(limitations_md(forecasts))
        sections += [forecast_section_md(s) for s in forecasts]
    if summaries or forecasts:
        sections.append(search_space_md((summaries or forecasts)[0]["search_space"]))
        if forecasts:
            sections[-1] += ("\n| persistence, climatology | none — baselines, forecast only, never eligible "
                             "for selection |\n| csi_persistence | quantile in {0.9, 0.95} (envelope, chosen by CV); "
                             "3-bin rolling-median smoothing — baseline, never eligible for selection |")
    return write_comparison_table(sections)
