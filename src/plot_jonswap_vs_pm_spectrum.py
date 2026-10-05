#!/usr/bin/env python3
"""
Compare one-sided variance spectrum S(omega) and cumulative energy concentration
for JONSWAP at several peak-enhancement values γ (default γ = 1 … 5; γ = 1 is
Pierson–Moskowitz). Same PM backbone + γ^r peak factor as ``waves.JONSWAP``.

Spectral shape follows the implementation in ``waves.JONSWAP`` (alpha=0.0081,
Bretschneider–type tail exp(-1.25 (omega_p/omega)^4), JONSWAP peak factor gamma^r).

IEEE-style typography (Times serif, ~single-column width). Outputs PNG/EPS/PDF.

Example::

    PYTHONPATH=src ./venv/bin/python src/plot_jonswap_vs_pm_spectrum.py \\
        --wind-speed 8 --gammas 1 2 3 4 5 --out figs/wave_spectrum_ieee

"""

from __future__ import annotations

import argparse
import os
from math import pi

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


def _ieee_rc_params(fig_width_in: float = 3.5, aspect: float = 1.15):
    """Approximate IEEEtran single-column figure (3.5 in wide)."""
    h = fig_width_in / aspect
    mpl.rcParams.update(
        {
            "figure.figsize": (fig_width_in, h),
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "Bitstream Vera Serif"],
            "mathtext.fontset": "dejavuserif",
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def omega_peak_from_wind(wind_speed: float, g: float = 9.81) -> float:
    """Match ``waves.JONSWAP``: ``fp = g/(2*pi*U)``, ``omega_p = 2*pi*fp``."""
    u = max(0.1, float(wind_speed))
    fp = g / (2 * pi * u)
    return 2 * pi * fp


def spectrum_pm_jonswap_parts(
    omega: np.ndarray,
    omega_p: float,
    gamma: float,
    g: float = 9.81,
    alpha: float = 0.0081,
):
    """
    Return S_PM(omega) and full JONSWAP S(omega) on angular frequency grid ``omega``.

    PM: one-sided variance density in m^2 s / rad (same units convention as ``waves.py``).
    """
    omega = np.asarray(omega, dtype=float)
    omega_p = float(omega_p)
    gamma = float(gamma)

    sigma_a = 0.07
    sigma_b = 0.09
    r = np.where(
        omega <= omega_p,
        np.exp(-((omega - omega_p) ** 2) / (2 * sigma_a**2 * omega_p**2)),
        np.exp(-((omega - omega_p) ** 2) / (2 * sigma_b**2 * omega_p**2)),
    )

    pm_core = alpha * g**2 / np.maximum(omega, 1e-12) ** 5 * np.exp(-1.25 * (omega_p / np.maximum(omega, 1e-12)) ** 4)
    S_pm = pm_core.copy()
    S_j = pm_core * (gamma**r)

    return S_pm, S_j, r


def cumulative_energy(omega: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Normalized cumulative variance int_0^omega S dw / int S dw (trapezoid)."""
    integrand = np.maximum(S, 0.0)
    d = np.diff(omega)
    if d.size == 0:
        return np.zeros_like(omega)
    avg = 0.5 * (integrand[1:] + integrand[:-1])
    increments = avg * d
    cum = np.concatenate([[0.0], np.cumsum(increments)])
    total = cum[-1]
    if total <= 1e-30:
        return np.zeros_like(omega)
    return cum / total


def main() -> None:
    p = argparse.ArgumentParser(description="Plot PM vs JONSWAP spectrum (IEEE-style).")
    p.add_argument("--wind-speed", type=float, default=8.0, help="Wind speed at 10 m (m/s), matches YAML/sim.")
    p.add_argument(
        "--gammas",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 3.0, 4.0, 5.0],
        metavar="G",
        help="JONSWAP peak enhancement γ (repeatable). γ=1 recovers Pierson–Moskowitz. Default: 1 2 3 4 5.",
    )
    p.add_argument(
        "--omega-max-factor",
        type=float,
        default=3.0,
        help="Integrate/plot up to this factor * omega_p (same span idea as waves.JONSWAP).",
    )
    p.add_argument("--n-points", type=int, default=800, help="Frequency grid resolution.")
    p.add_argument("--out", type=str, default="figs/wave_spectrum_pm_jonswap", help="Output path without extension.")
    p.add_argument("--width-in", type=float, default=3.5, help="Figure width in inches (IEEE single column ~3.5).")
    args = p.parse_args()

    g = 9.81
    omega_p = omega_peak_from_wind(args.wind_speed, g)
    ome_low = 0.2 * omega_p
    ome_high = float(args.omega_max_factor) * omega_p
    omega = np.linspace(ome_low, ome_high, int(args.n_points))

    gammas = [float(g) for g in args.gammas]
    cmap = mpl.colormaps.get_cmap("viridis")
    colors = cmap(np.linspace(0.12, 0.92, max(len(gammas), 1)))

    _ieee_rc_params(fig_width_in=args.width_in, aspect=1.35)
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.12},
    )

    linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    for i, gm in enumerate(gammas):
        _S_pm, S_j, _r = spectrum_pm_jonswap_parts(omega, omega_p, gm, g=g)
        c = colors[i % len(colors)]
        ls = linestyles[i % len(linestyles)]
        if abs(gm - 1.0) < 1e-9:
            lbl = r"$\gamma=1$ (Pierson–Moskowitz)"
        else:
            lbl = rf"$\gamma={gm:g}$"
        ax1.plot(omega, S_j, color=c, linestyle=ls, linewidth=1.1, label=lbl)
        cum_j = cumulative_energy(omega, S_j)
        ax2.plot(omega, cum_j, color=c, linestyle=ls, linewidth=1.1, label=lbl)

    ax1.set_ylabel(r"$S_\zeta(\omega)$ (m$^2\,$s/rad)")
    ax1.set_title(f"JONSWAP variance spectrum ($U_{{10}}={args.wind_speed:g}$ m/s, $\\omega_p={omega_p:.3f}$ rad/s)")
    ax1.grid(True, linestyle=":", linewidth=0.5, color="0.65")
    ax1.set_xlim(ome_low, ome_high)

    ax2.set_xlabel(r"$\omega$ (rad/s)")
    ax2.set_ylabel("Energy fraction")
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, linestyle=":", linewidth=0.5, color="0.65")

    # Margins + room on the right for an external legend (avoid overlapping spectrum peaks).
    fig.subplots_adjust(left=0.14, right=0.82, top=0.94, bottom=0.11, hspace=0.18)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        fontsize=7,
        frameon=True,
        fancybox=False,
        edgecolor="0.5",
        framealpha=1.0,
    )

    out_base = args.out
    d = os.path.dirname(out_base)
    if d:
        os.makedirs(d, exist_ok=True)
    for ext in (".png", ".pdf", ".eps"):
        path = out_base + ext
        fig.savefig(path)
        print("Wrote", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
