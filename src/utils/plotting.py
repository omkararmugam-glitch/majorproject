"""Shared matplotlib styling: one palette and chrome for every figure.

Colours follow a validated categorical order (fixed, never cycled), a single-hue
sequential blue ramp for magnitude, and a blue<->red diverging pair with a gray
neutral midpoint. Text uses ink tokens, never series colours.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
CRITICAL = "#d03b3b"

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#6da7ec", NEUTRAL, "#ec8a89", "#b42828"])


def apply_style() -> None:
    """Set rcParams for recessive axes/grid, ink-coloured text and the light surface."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK_PRIMARY,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "text.color": INK_PRIMARY, "legend.frameon": False,
        "legend.fontsize": 8.5, "lines.linewidth": 2.0, "font.family": "DejaVu Sans",
        "figure.titlesize": 12, "figure.titleweight": "semibold",
    })


def save(fig: plt.Figure, path: Path, dpi: int = 160) -> Path:
    """Tight-layout, save and close ``fig``. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
