"""Calibration machinery for Phase 7: spread first, then reliability, ECE and risk-coverage (pure functions + plots).

``pairs`` is a list of (confidence, correct) with correct in {0, 1}. Nothing here reads the run or re-weights
anything: the confidence score is frozen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BUCKET_HIGH, BUCKET_MEDIUM = 0.75, 0.50          # src.config CONFIDENCE_BUCKETS, for labels only


def spread(scores: list[float]) -> dict:
    """How much the score varies. ``compressed`` means the calibration figures are degenerate."""
    s = np.asarray(scores, dtype=float)
    if not len(s):
        return {"n": 0, "compressed": True, "why": ["no scores"]}
    high = float(np.mean(s >= BUCKET_HIGH))
    medium = float(np.mean((s >= BUCKET_MEDIUM) & (s < BUCKET_HIGH)))
    low = float(np.mean(s < BUCKET_MEDIUM))
    why = []
    if max(high, medium, low) >= 0.8:
        why.append("at least 80 % of the scores fall in one bucket")
    if float(s.std()) < 0.1:
        why.append("standard deviation below 0.10")
    if len(set(np.round(s, 2))) < 5:
        why.append("fewer than 5 distinct values")
    q = np.quantile(s, [0, 0.25, 0.5, 0.75, 1])
    return {"n": int(len(s)), "min": float(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]),
            "max": float(q[4]), "sd": float(s.std()), "distinct": int(len(set(np.round(s, 2)))),
            "share_high": high, "share_medium": medium, "share_low": low, "compressed": bool(why), "why": why}


def reliability(pairs: list[tuple[float, int]], bins: int = 5) -> list[dict]:
    """Equal-width bins; empty bins are omitted. A score of 1.0 belongs to the last bin."""
    out = []
    for b in range(bins):
        sel = [(c, y) for c, y in pairs if min(bins - 1, int(c * bins + 1e-9)) == b]
        if sel:
            out.append({"lo": b / bins, "hi": (b + 1) / bins, "n": len(sel),
                        "confidence": float(np.mean([c for c, _ in sel])), "accuracy": float(np.mean([y for _, y in sel]))})
    return out


def ece(pairs: list[tuple[float, int]], bins: int = 5) -> float | None:
    """Expected calibration error: n-weighted |accuracy - confidence| over the bins."""
    if not pairs:
        return None
    return float(sum(b["n"] * abs(b["accuracy"] - b["confidence"]) for b in reliability(pairs, bins)) / len(pairs))


def risk_coverage(pairs: list[tuple[float, int]]) -> list[dict]:
    """Error rate when only scores >= t are answered. Tied scores enter together (no order exists among them)."""
    out = []
    for t in sorted({c for c, _ in pairs}, reverse=True):
        sel = [y for c, y in pairs if c >= t]
        out.append({"threshold": float(t), "coverage": len(sel) / len(pairs), "risk": 1 - sum(sel) / len(sel),
                    "n": len(sel)})
    return out


def component_association(rows: list[dict]) -> list[dict]:
    """Per confidence component: point-biserial r with correctness (None where either side has no variance)."""
    names = sorted({k for r in rows for k in r["components"]})
    out = []
    for name in names:
        sel = [(r["components"][name]["value"], r["correct"]) for r in rows
               if r["components"].get(name, {}).get("applies")]
        x, y = np.array([a for a, _ in sel], float), np.array([b for _, b in sel], float)
        varies = bool(len(sel) > 1 and x.std() > 1e-12)
        r_ = float(np.corrcoef(x, y)[0, 1]) if varies and y.std() > 1e-12 else None
        out.append({"component": name, "n": len(sel), "mean": float(x.mean()) if len(sel) else None,
                    "varies": varies, "r_with_correct": r_})
    return out


# --------------------------------------------------------------------------- figures (one series each)
def plot_distribution(scores: list[float], title: str, path: Path) -> Path:
    from src.utils import plotting as P
    import matplotlib.pyplot as plt

    P.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(scores, bins=np.linspace(0, 1, 21), color=P.SERIES[0], edgecolor=P.SURFACE, linewidth=2)
    for x, label in ((BUCKET_MEDIUM, "Medium"), (BUCKET_HIGH, "High")):
        ax.axvline(x, color=P.INK_MUTED, lw=1, ls="--")
        ax.text(x + 0.01, 0.94, f"{label} from {x:.2f}", transform=ax.get_xaxis_transform(), color=P.INK_SECONDARY,
                fontsize=8)
    ax.set(xlim=(0, 1), xlabel="Confidence score", ylabel="Questions", title=f"{title} (n = {len(scores)})")
    ax.margins(y=0.2)
    ax.yaxis.get_major_locator().set_params(integer=True)
    return P.save(fig, path)


def plot_reliability(pairs: list[tuple[float, int]], title: str, path: Path) -> Path:
    from src.utils import plotting as P
    import matplotlib.pyplot as plt

    P.apply_style()
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=P.INK_MUTED, lw=1, ls="--", clip_on=False, label="perfect calibration")
    ax.legend(loc="upper left")
    b = reliability(pairs)
    ax.plot([x["confidence"] for x in b], [x["accuracy"] for x in b], color=P.SERIES[0], marker="o", ms=8,
            mec=P.SURFACE, mew=2)
    for x in b:
        ax.annotate(f"n={x['n']}", (x["confidence"], x["accuracy"]), xytext=(7, -12), textcoords="offset points",
                    fontsize=8, color=P.INK_SECONDARY)
    e = ece(pairs)
    sub = "no labelled cases" if e is None else f"ECE {e:.3f}, n = {len(pairs)}"
    ax.set(xlim=(0, 1.08), ylim=(-0.08, 1.08), xlabel="Mean confidence in bin", ylabel="Observed share correct",
           title=f"{title}\n{sub}")
    return P.save(fig, path)


def plot_risk_coverage(pairs: list[tuple[float, int]], title: str, path: Path) -> Path:
    from src.utils import plotting as P
    import matplotlib.pyplot as plt

    P.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rc = risk_coverage(pairs)
    ax.plot([x["coverage"] for x in rc], [x["risk"] for x in rc], color=P.SERIES[0], marker="o", ms=8,
            mec=P.SURFACE, mew=2)
    ax.set(xlim=(0, 1.05), ylim=(-0.05, 1.05), xlabel="Coverage (share kept, most confident first)",
           ylabel="Risk (error rate among kept)", title=f"{title}\nn = {len(pairs)}; tied scores enter together")
    return P.save(fig, path)


def plot_sweep(points: list[dict], operating: float, title: str, path: Path) -> Path:
    from src.utils import plotting as P
    import matplotlib.pyplot as plt

    P.apply_style()
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for key, label, color, ls in (("recall", "Recall", P.SERIES[0], "-"), ("precision", "Precision", P.SERIES[1], "--")):
        xy = [(p["threshold"], p[key]) for p in points if p[key] is not None]
        if xy:
            ax.plot([a for a, _ in xy], [b for _, b in xy], color=color, ls=ls, label=label)
    ax.axvline(operating, color=P.INK_MUTED, lw=1)
    ax.text(operating + 0.01, 0.04, f"operating point {operating:g}", color=P.INK_SECONDARY, fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1.08), xlabel="A6 contradiction threshold", ylabel="Precision / recall", title=title)
    ax.legend(loc="lower left")
    return P.save(fig, path)
