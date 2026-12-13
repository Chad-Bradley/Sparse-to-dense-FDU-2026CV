"""Shared plotting style for report figures.

Colors come from the dataviz reference palette (light surface).  Figures use
English labels on purpose: the training server has no reliable CJK font, and
the report captions carry the Chinese text.

All scripts should import this module instead of re-declaring colors.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- palette -----------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Fixed categorical order; assign in sequence, never cycle.
SERIES = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]
NEUTRAL = INK_2
STATUS = {
    "good": "#0aac23",
    "warning": "#fbb315",
    "serious": "#f18a59",
    "critical": "#dc3c3d",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "figures"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })


def style_axes(ax, grid_axis: str = "y") -> None:
    """Recessive grid and open top/right spines."""
    ax.set_facecolor(SURFACE)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def save(fig, stem) -> Path:
    """Save PNG (200 dpi) and PDF next to each other; return the PNG path."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=200, facecolor=SURFACE,
                bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)
    return stem.with_suffix(".png")


def end_label(ax, x, y, text, color, dx=0.15, fontsize=8):
    """Direct label at a line end (identity without legend-only color)."""
    ax.annotate(
        text, xy=(x, y), xytext=(dx, 0), textcoords="offset points",
        color=color, fontsize=fontsize, va="center", ha="left",
    )
