"""The Data page's EDA figures, drawn by the same ``src.eda`` functions on the site's stored cleaned record (trainable
rows, the page's default "unflagged" variant) and the stored cleaning report. PNG bytes; nothing is redrawn by hand.

A figure that cannot be drawn for a dataset is returned as its reason (the page shows the same "Not drawn" notice).
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

FIGURES = (("monthly_efficiency", "Monthly efficiency: Pmax / Gt"), ("pmax_vs_gt", "Power against irradiance"),
           ("correlation", "Correlation of permitted features and target"),
           ("diurnal", "Average diurnal profile by month"), ("availability", "Data availability (calendar heatmap)"),
           ("gt_distribution", "Irradiance distribution"), ("ratio_residuals", "Flagged rows: ratio residuals"))


def _report(site_id: str, run_id: Optional[str]):
    from reports import _util as U
    from src.contracts import CleaningReport
    d = U.read_json(site_id, run_id, "cleaning_report.json")
    return CleaningReport(**d) if d else None


def eda_figures(site_id: str, run_id: Optional[str] = None) -> list[dict]:
    """[{"id", "title", "png": [bytes, ...]} or {"id", "title", "reason"}] for the Data report."""
    from app.components.pipeline import _EDA_LOCK
    from src import eda
    from src.site_data import load_site_clean
    df = load_site_clean(site_id)
    rep = _report(site_id, run_id)
    specs = {"pmax_vs_gt": eda.plot_pmax_vs_gt, "monthly_efficiency": eda.plot_monthly_efficiency,
             "diurnal": eda.plot_diurnal_profiles, "correlation": eda.plot_correlation,
             "availability": eda.plot_availability_calendar, "gt_distribution": eda.plot_gt_distribution}
    if rep is not None:
        specs["ratio_residuals"] = lambda d: eda.plot_ratio_residuals(d, rep)
    out = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with _EDA_LOCK, tempfile.TemporaryDirectory() as tmp:
        saved, eda.OUT = eda.OUT, Path(tmp)
        try:
            for fid, title in FIGURES:
                fn = specs.get(fid)
                if fn is None:
                    out.append({"id": fid, "title": title, "reason": "no cleaning report is stored for this site"})
                    continue
                try:
                    res = fn(df)
                    paths = res if isinstance(res, list) else [res]
                    out.append({"id": fid, "title": title, "png": [Path(p).read_bytes() for p in paths
                                                                    if Path(p).suffix == ".png"]})
                except Exception as exc:  # noqa: BLE001  (the page shows "Not drawn" for the same cases)
                    out.append({"id": fid, "title": title, "reason": f"{type(exc).__name__}: {exc}"})
                finally:
                    plt.close("all")
        finally:
            eda.OUT = saved
    return out


def attach(ctx: dict) -> dict:
    """Add the EDA figures to a data-report context as a section (base64 PNGs), in the page's order."""
    import base64
    from reports import _util as U
    if ctx.get("figures_for") != "data":
        return ctx
    try:
        figs = eda_figures(ctx["site_id"], ctx["run_id"])
    except Exception as exc:  # noqa: BLE001  (no cleaned record: the section says so)
        ctx["sections"].append(U.section("EDA figures", U.notice(
            f"Not drawn: the cleaned record could not be read ({type(exc).__name__}).", "notice")))
        return ctx
    blocks = []
    for f in figs:
        if f.get("png"):
            for i, b in enumerate(f["png"]):
                blocks.append({"type": "figure", "title": f["title"] + (f" ({i + 1})" if len(f["png"]) > 1 else ""),
                               "png_b64": base64.b64encode(b).decode("ascii")})
        else:
            blocks.append(U.notice(f"{f['title']}: not drawn for this dataset ({f.get('reason')}).", "notice"))
    idx = next((i for i, s in enumerate(ctx["sections"]) if s["title"] == "Provenance tags"), len(ctx["sections"]))
    ctx["sections"].insert(idx, U.section("EDA figures (as on the Data page)", *blocks))
    return ctx
