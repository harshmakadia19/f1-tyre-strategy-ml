"""Shared plotting style so every figure in the project looks the same.

* matplotlib / seaborn -> static PNG figures for the report (reports/figures)
* plotly               -> interactive HTML figures (reports/figures/interactive)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

from . import config


def set_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10,
        "grid.color": "#e6e6e6", "lines.linewidth": 2, "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=["#257de0", "#f47230", "#00b894", "#f2a600",
                                             "#6a4ce2", "#ec4647", "#008a17", "#ee7fac"]),
    })


def savefig(fig, name: str):
    """Save a matplotlib figure as reports/figures/<name>.png."""
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def save_plotly(fig, name: str):
    """Save a plotly figure as a standalone interactive HTML file."""
    path = config.INTERACTIVE_DIR / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path


PLOTLY_TEMPLATE = "plotly_white"
