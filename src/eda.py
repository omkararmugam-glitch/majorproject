"""Section 10 — exploratory figures saved to ``artifacts/figures`` plus a facts-only findings file.

Figures use trainable (unflagged, non-null) rows unless a figure is explicitly
about the flags or about data availability.
"""
from __future__ import annotations

import calendar
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG  # noqa: E402
from src.contracts import CleaningReport  # noqa: E402
from src.utils import plotting as P  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger(__name__)


def _floor(df: pd.DataFrame) -> float:
    """Derived validity floor of this dataset: the lowest irradiance observed (data, not a constant)."""
    return float(df["irradiance"].min())
OUT = CFG.FIGURES_DIR
MONTH_ABBR = [calendar.month_abbr[m] for m in range(1, 13)]


def _trainable(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["is_trainable"]].copy()


def monthly_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean Pmax/Gt on trainable rows and on all rows with Pmax, plus mean module temp."""
    t = df[CFG.TIME_COL].dt.month
    has_p = df[CFG.TARGET].notna()
    ratio = df[CFG.TARGET] / df["irradiance"]
    out = pd.DataFrame({
        "ratio_trainable": ratio[df["is_trainable"]].groupby(t[df["is_trainable"]]).mean(),
        "ratio_all": ratio[has_p].groupby(t[has_p]).mean(),
        "temp_mid_mean": df.loc[df["is_trainable"], "module_temp"].groupby(t[df["is_trainable"]]).mean(),
        "days": df[CFG.TIME_COL].dt.date.groupby(t).nunique(),
    })
    out.index.name = "month"
    return out


def plot_pmax_vs_gt(df: pd.DataFrame) -> Path:
    """Fig 1: Pmax vs Gt scatter coloured by Temp_Mid_avg. Returns the saved path."""
    P.apply_style()
    d = _trainable(df).sort_values("module_temp")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(d["irradiance"], d[CFG.TARGET], c=d["module_temp"], cmap=P.SEQ_BLUE, s=4, alpha=0.7,
                    linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("Module temperature Temp_Mid_avg (°C)", color=P.INK_SECONDARY)
    cb.outline.set_visible(False)
    floor = _floor(df)
    ax.axvline(floor, color=P.INK_MUTED, lw=1, ls="--")
    ax.text(floor + 10, ax.get_ylim()[1] * 0.97, f"validity floor\n{floor:.0f} W/m²",
            va="top", fontsize=8, color=P.INK_SECONDARY)
    ax.set(xlabel="Plane-of-array irradiance Gt (W/m²)", ylabel="Pmax (W)",
           title=f"Pmax vs irradiance, coloured by module temperature (n = {len(d):,} trainable rows)")
    return P.save(fig, OUT / "01_pmax_vs_gt.png")


def plot_monthly_efficiency(df: pd.DataFrame) -> Path:
    """Fig 2: monthly mean Pmax/Gt (top) and mean module temperature (bottom). Returns the saved path."""
    P.apply_style()
    m = monthly_efficiency(df)
    x = m.index.to_numpy()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    ax.plot(x, m["ratio_all"], color=P.INK_MUTED, lw=1.5, ls="--", marker="o", ms=4,
            label="all rows with Pmax (incl. flagged)")
    ax.plot(x, m["ratio_trainable"], color=P.SERIES[0], lw=2.5, marker="o", ms=8,
            markeredgecolor=P.SURFACE, markeredgewidth=2, label="trainable rows")
    # the months THIS file has: first, last, highest and lowest (a file need not hold January or July)
    r = m["ratio_trainable"].dropna()
    low_mo = r.idxmin() if len(r) else None
    for mo in sorted({r.index[0], r.index[-1], r.idxmax(), low_mo} if len(r) else ()):
        v = r[mo]
        ax.annotate(f"{v:.3f}", (mo, v), xytext=(0, -18 if mo == low_mo else 12), textcoords="offset points",
                    ha="center", fontsize=9.5, fontweight="semibold", color=P.INK_PRIMARY)
    for mo in r.index[m.loc[r.index, "days"] < 20]:
        ax.annotate(f"{MONTH_ABBR[mo - 1]}: {int(m.loc[mo, 'days'])} days only", (mo, r[mo]),
                    xytext=(-8, 22), textcoords="offset points", ha="right", fontsize=8,
                    color=P.INK_SECONDARY, arrowprops={"arrowstyle": "-", "color": P.INK_MUTED, "lw": 0.8})
    lo, hi = m[["ratio_all", "ratio_trainable"]].min().min(), m[["ratio_all", "ratio_trainable"]].max().max()
    ax.set_ylim(lo - 0.006, hi + 0.004)
    ax.set_ylabel("Mean Pmax / Gt (m²)\n= effective area × efficiency")
    ax.set_title("Mean Pmax / Gt by month (trainable rows)", loc="left")
    ax.legend(loc="upper center", ncol=2)
    ax2.bar(x, m["temp_mid_mean"], color=P.SERIES[1], width=0.6)
    for xi, v in zip(x, m["temp_mid_mean"]):
        ax2.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=P.INK_SECONDARY)
    ax2.set_ylabel("Mean module\ntemp (°C)")
    ax2.set_ylim(0, m["temp_mid_mean"].max() * 1.25)
    ax2.set_xticks(x, [MONTH_ABBR[i - 1] for i in x])
    return P.save(fig, OUT / "02_monthly_efficiency_ratio.png", dpi=200)


def _small_multiples(df: pd.DataFrame, col: str, ylabel: str, title: str, color: str, fname: str) -> Path:
    P.apply_style()
    d = _trainable(df)
    d["tod"] = d[CFG.TIME_COL].dt.hour + d[CFG.TIME_COL].dt.minute / 60
    d["month"] = d[CFG.TIME_COL].dt.month
    prof = d.groupby(["month", "tod"])[col].mean()
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5), sharex=True, sharey=True)
    for mo, ax in zip(range(1, 13), axes.ravel()):
        if mo in prof.index.get_level_values(0):
            s = prof.loc[mo]
            ax.plot(s.index, s.values, color=color, lw=1.8)
        ax.set_title(MONTH_ABBR[mo - 1], fontsize=9.5)
        ax.set_xlim(6, 18.5)
        ax.set_xticks([6, 9, 12, 15, 18])
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1, :]:
        ax.set_xlabel("Hour of day")
    fig.suptitle(title, x=0.01, ha="left")
    return P.save(fig, OUT / fname)


def plot_diurnal_profiles(df: pd.DataFrame) -> list[Path]:
    """Fig 3a/3b: mean diurnal Pmax and Gt by month (small multiples, separate scales)."""
    return [
        _small_multiples(df, CFG.TARGET, "Pmax (W)", "Mean diurnal Pmax profile by month (trainable rows)",
                         P.SERIES[0], "03a_diurnal_pmax_by_month.png"),
        _small_multiples(df, "irradiance", "Gt (W/m²)", "Mean diurnal irradiance Gt profile by month (trainable rows)",
                         P.SERIES[1], "03b_diurnal_gt_by_month.png"),
    ]


def permitted_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the permitted feature pool and the target (trainable rows)."""
    cols = [CFG.TARGET, *CFG.FEATURE_POOL]
    return _trainable(df)[cols].corr()


def plot_correlation(df: pd.DataFrame) -> Path:
    """Fig 4: correlation matrix of permitted features + target only (no electrical columns)."""
    P.apply_style()
    c = permitted_correlations(df)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(c.values, cmap=P.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(c)), c.columns)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            v = c.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if abs(v) > 0.6 else P.INK_PRIMARY)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    ax.set_title("Correlation — permitted features and target only")
    return P.save(fig, OUT / "04_correlation_permitted.png")


def plot_availability_calendar(df: pd.DataFrame) -> Path:
    """Fig 5: day x month heatmap of row counts; missing dates marked. Returns the saved path."""
    P.apply_style()
    t = df[CFG.TIME_COL]
    counts = t.groupby([t.dt.day, t.dt.month]).size().unstack()
    grid = counts.reindex(index=range(1, 32), columns=range(1, 13))
    year = int(t.dt.year.iloc[0])
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    cmap = P.SEQ_BLUE.copy()
    cmap.set_bad(P.SURFACE)
    im = ax.imshow(np.ma.masked_invalid(grid.values.astype(float)), cmap=cmap, aspect="auto")
    first, last = t.min().normalize(), t.max().normalize()
    for mo in range(1, 13):
        for day in range(1, calendar.monthrange(year, mo)[1] + 1):
            ts = pd.Timestamp(year=year, month=mo, day=day)
            if np.isnan(grid.loc[day, mo]) and first <= ts <= last:
                ax.add_patch(plt.Rectangle((mo - 1.5, day - 1.5), 1, 1, facecolor=P.NEUTRAL,
                                           edgecolor=P.CRITICAL, lw=0.8))
                ax.text(mo - 1, day - 1, "×", ha="center", va="center", fontsize=9, color=P.CRITICAL)
    ax.set_xticks(range(12), MONTH_ABBR)
    ax.set_yticks(range(0, 31, 2), range(1, 32, 2))
    ax.set_ylabel("Day of month")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Rows recorded that day (10-min samples, Gt ≥ 100)", color=P.INK_SECONDARY)
    cb.outline.set_visible(False)
    n_missing = int(sum(np.isnan(grid.loc[d, m]) for m in range(1, 13)
                        for d in range(1, calendar.monthrange(year, m)[1] + 1)))
    ax.set_title(f"Data availability — × = date with no data ({n_missing} days); "
                 "blank = date does not exist")
    return P.save(fig, OUT / "05_availability_calendar.png")


def plot_gt_distribution(df: pd.DataFrame) -> Path:
    """Fig 6: Gt histogram with the 100 W/m² floor annotated. Returns the saved path."""
    P.apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(df["irradiance"], bins=np.arange(0, 1150, 25), color=P.SERIES[0], edgecolor=P.SURFACE, linewidth=1)
    floor = _floor(df)
    ax.axvspan(0, floor, color=P.NEUTRAL, zorder=0)
    ax.axvline(floor, color=P.CRITICAL, lw=1.5)
    ax.text(floor / 2, ax.get_ylim()[1] * 0.6, "outside validity\ndomain:\nno data",
            ha="center", fontsize=8.5, color=P.INK_SECONDARY)
    ax.text(floor + 12, ax.get_ylim()[1] * 0.93,
            f"irradiance ≥ {floor:.0f} W/m² (min observed {df['irradiance'].min():.2f})",
            fontsize=8.5, color=P.INK_PRIMARY)
    ax.set(xlim=(0, 1125), xlabel="Gt (W/m²)", ylabel="Rows",
           title="Irradiance distribution — the file is pre-filtered at 100 W/m²")
    return P.save(fig, OUT / "06_gt_distribution.png")


def plot_ratio_residuals(df: pd.DataFrame, report: CleaningReport) -> Path:
    """Fig 7: Pmax/Gt vs module temperature with the reference expectation and the flagged rows."""
    P.apply_style()
    note = next(n for n in report.notes if n["rule"] == "ratio_anomaly")
    sigma, zthr = note["robust_sigma"], note["z_threshold"]
    d = df.loc[df["ratio"].notna()].copy()
    flags = d["quality_flag"].fillna("")
    high, low = flags.str.contains("ratio_high"), flags.str.contains("ratio_low")
    ymax = 0.45
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ok = ~high & ~low
    ax.scatter(d.loc[ok, "module_temp"], d.loc[ok, "ratio"], s=3, color=P.INK_MUTED, alpha=0.35,
               linewidths=0, rasterized=True, label=f"not ratio-flagged ({int(ok.sum()):,})")
    ax.scatter(d.loc[high, "module_temp"], d.loc[high, "ratio"].clip(upper=ymax - 0.003), s=12,
               color=P.SERIES[1], edgecolor=P.SURFACE, linewidths=0.5, label=f"ratio_high ({int(high.sum())})")
    ax.scatter(d.loc[low, "module_temp"], d.loc[low, "ratio"], s=12, color=P.SERIES[0],
               edgecolor=P.SURFACE, linewidths=0.5, label=f"ratio_low ({int(low.sum())})")
    knots = pd.DataFrame(note["reference_knots"])
    tt = np.linspace(d["module_temp"].min(), d["module_temp"].max(), 200)
    ref = np.interp(tt, knots["temp_knot"], knots["ratio_knot"])
    ax.plot(tt, ref, color=P.INK_PRIMARY, lw=2, label="reference: binned median vs temperature")
    ax.plot(tt, ref + zthr * sigma, color=P.INK_SECONDARY, lw=1, ls="--", label=f"±{zthr:g} robust σ")
    ax.plot(tt, ref - zthr * sigma, color=P.INK_SECONDARY, lw=1, ls="--")
    ax.axhline(note["hard_max"], color=P.CRITICAL, lw=1)
    ax.text(tt.max(), note["hard_max"] + 0.004, f"hard cap {note['hard_max']} (physically implausible)",
            fontsize=8, color=P.INK_SECONDARY, ha="right")
    n_clip = int((d["ratio"] > ymax).sum())
    ax.set(ylim=(0, ymax), xlabel="Module temperature Temp_Mid_avg (°C)", ylabel="Pmax / Gt (m²)",
           title=f"Ratio-anomaly rule — {n_clip} points above {ymax} drawn at the top edge "
                 f"(max {d['ratio'].max():.2f})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    return P.save(fig, OUT / "07_ratio_residual_flags.png")


def write_findings(df: pd.DataFrame, report: CleaningReport) -> Path:
    """Write ``eda_findings.md`` — computed facts only. Returns the saved path."""
    tr = _trainable(df)
    m = monthly_efficiency(df)
    corr = permitted_correlations(df)[CFG.TARGET].drop(CFG.TARGET).sort_values(ascending=False)
    hour_peak = tr.groupby(tr[CFG.TIME_COL].dt.hour)[CFG.TARGET].mean()
    gaps_days = [g for g in report.gaps if g["kind"] == "missing_days"]
    lines = [
        "# EDA findings (facts computed from the data)",
        "",
        f"- Rows: {report.rows_in:,}; trainable: {report.rows_trainable:,}; flagged/untrainable: "
        f"{report.rows_in - report.rows_trainable:,} ({100 * (1 - report.rows_trainable / report.rows_in):.2f}%).",
        f"- Gt range {df['irradiance'].min():.4f}–{df['irradiance'].max():.2f} W/m²: the file contains no rows below "
        f"{_floor(df):.0f} W/m² (Fig 6).",
        f"- Distinct days observed: {sum(report.monthly_coverage.values())}. Missing-date runs: "
        + "; ".join(f"{g['start']}→{g['end']} ({g['duration']})" for g in gaps_days) + " (Fig 5).",
        "",
        "## Efficiency ratio Pmax/Gt by month (Fig 2)",
        "",
        "| Month | Days | Mean Pmax/Gt (trainable) | Mean Pmax/Gt (all rows with Pmax) | Mean module temp °C |",
        "|---|---:|---:|---:|---:|",
    ]
    for mo, r in m.iterrows():
        lines.append(f"| {MONTH_ABBR[mo - 1]} | {int(r['days'])} | {r['ratio_trainable']:.4f} | "
                     f"{r['ratio_all']:.4f} | {r['temp_mid_mean']:.1f} |")
    rr = m["ratio_trainable"]
    lines += [
        "",
        f"- Trainable-row ratio: highest {rr.max():.4f} ({MONTH_ABBR[rr.idxmax() - 1]}), lowest {rr.min():.4f} "
        f"({MONTH_ABBR[rr.idxmin() - 1]}). Correlation between monthly mean ratio and monthly mean module "
        f"temperature: {np.corrcoef(rr, m['temp_mid_mean'])[0, 1]:.3f}.",
        "- The 'all rows' column includes rows later flagged by the ratio rule; flagged rows raise the mean "
        "because most ratio flags are on the high side.",
        "",
        "## Correlation with Pmax — permitted features only, trainable rows (Fig 4)",
        "",
        *[f"- {k}: {v:.4f}" for k, v in corr.items()],
        "",
        "## Diurnal shape (Fig 3a/3b)",
        "",
        f"- Mean trainable Pmax peaks at hour {int(hour_peak.idxmax())} ({hour_peak.max():.1f} W).",
        f"- Earliest/latest observation: {df[CFG.TIME_COL].dt.strftime('%H:%M').min()} / "
        f"{df[CFG.TIME_COL].dt.strftime('%H:%M').max()}.",
        "",
        "## Cleaning flags (Fig 7)",
        "",
        *[f"- {k}: {v}" for k, v in report.flagged_counts.items() if v],
        "",
        "## Figures",
        "",
        "01_pmax_vs_gt · 02_monthly_efficiency_ratio · 03a/03b diurnal profiles · 04_correlation_permitted · "
        "05_availability_calendar · 06_gt_distribution · 07_ratio_residual_flags",
    ]
    path = OUT / "eda_findings.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_eda(df: pd.DataFrame, report: CleaningReport) -> list[Path]:
    """Produce every EDA figure and the findings file. Returns the saved paths."""
    paths = [plot_pmax_vs_gt(df), plot_monthly_efficiency(df), *plot_diurnal_profiles(df),
             plot_correlation(df), plot_availability_calendar(df), plot_gt_distribution(df),
             plot_ratio_residuals(df, report), write_findings(df, report)]
    log.info("EDA: wrote %d files to %s", len(paths), OUT)
    return paths
