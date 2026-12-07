"""Shared plotting style for report figures (static, light mode, print-friendly).

Palette: validated categorical slots 1-3 (blue, orange, aqua) + neutral gray.
Orange/aqua sit below 3:1 contrast on white, so every chart that uses them
carries direct text labels (axis tick labels or annotations)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STRATEGY_COLORS = {
    "Value-first (<=3s)": BLUE,
    "Early build-up": ORANGE,
    "Late reveal": AQUA,
    "No timed value": GRAY,
}


def set_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
    })


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def save_table(df, name: str) -> Path:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path)
    return path
