"""Matplotlib rcParams and helpers for IEEE-style publication figures."""

from __future__ import annotations

import matplotlib as mpl


def apply_ieee_style(*, use_tex: bool = False) -> None:
    """Configure matplotlib for IEEE single/double-column figures."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "lines.linewidth": 1.0,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "0.8",
            "text.usetex": bool(use_tex),
            "mathtext.fontset": "stix",
        }
    )


def panel_label(ax, label: str, x: float = -0.12, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        f"({label})",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left",
    )


# IEEE column widths (inches)
COL_SINGLE = 3.5
COL_DOUBLE = 7.16
