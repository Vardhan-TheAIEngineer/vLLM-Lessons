"""One consistent plot style for every lesson, so plots are comparable side by side.

Colors are a fixed, colorblind-validated categorical order. A series keeps its color
across lessons (e.g. "naive" is always slot 1) — color follows the entity, never its rank.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: we save PNGs, never open windows
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10,   # ships with matplotlib: identical on every OS
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2, "lines.linewidth": 2,
        "legend.frameon": False, "legend.labelcolor": INK_2,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def new_fig(nrows=1, ncols=1, w=7.5, h=4.2):
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)


def label_line_end(ax, x, y, text) -> None:
    """Direct label at the end of a line (identity never relies on color alone)."""
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK_2)


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
