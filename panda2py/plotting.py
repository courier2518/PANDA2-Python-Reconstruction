"""
plotting.py -- solver graphics in the Gruvbox Light color theme.

The palette below is the Gruvbox Light scheme (Pavel Pertsev's gruvbox),
applied here as a matplotlib theme: warm parchment background (bg0 =
#fbf1c7), dark warm-gray foreground (fg1 = #3c3836), and the "faded"
accent set for data series -- an aesthetic choice requested for panda2py's
output graphics.

Figures produced (all optional, behind the CLI --plot flag):
  1. plot_module()  : discretized module cross-section with the BOSOR4-type
                      staggered mesh, the critical buckling mode overlaid,
                      and the lambda(m) eigenvalue curve ([B4] Sec. 5.2
                      "Finding the Minimum Buckling Load" -- BOSOR4 users
                      were told to plot exactly this curve vs. wavenumber).
  2. plot_margins() : PANDA2-style margin summary per load case as a
                      horizontal bar chart (negative margins flagged red).
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")                     # headless
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------- palette
GRUVBOX = {
    "bg0":    "#fbf1c7",   # main background
    "bg1":    "#ebdbb2",
    "bg2":    "#d5c4a1",
    "bg3":    "#bdae93",
    "fg0":    "#282828",
    "fg1":    "#3c3836",   # main foreground
    "fg2":    "#504945",
    "fg3":    "#665c54",
    "gray":   "#928374",
    # "faded" accents (the light-mode set)
    "red":    "#9d0006",
    "green":  "#79740e",
    "yellow": "#b57614",
    "blue":   "#076678",
    "purple": "#8f3f71",
    "aqua":   "#427b58",
    "orange": "#af3a03",
    # "neutral" accents (slightly brighter, for fills)
    "red_n":    "#cc241d",
    "green_n":  "#98971a",
    "yellow_n": "#d79921",
    "blue_n":   "#458588",
    "purple_n": "#b16286",
    "aqua_n":   "#689d6a",
    "orange_n": "#d65d0e",
}

_CYCLE = [GRUVBOX[c] for c in
          ("blue", "orange", "green", "purple", "red", "aqua", "yellow")]


def apply_theme():
    """Install the Gruvbox Light theme into matplotlib rcParams."""
    g = GRUVBOX
    plt.rcParams.update({
        "figure.facecolor": g["bg0"],
        "savefig.facecolor": g["bg0"],
        "axes.facecolor":   g["bg0"],
        "axes.edgecolor":   g["fg3"],
        "axes.labelcolor":  g["fg1"],
        "axes.titlecolor":  g["fg0"],
        "text.color":       g["fg1"],
        "xtick.color":      g["fg2"],
        "ytick.color":      g["fg2"],
        "grid.color":       g["bg2"],
        "grid.linestyle":   "-",
        "grid.linewidth":   0.7,
        "axes.grid":        True,
        "axes.axisbelow":   True,
        "axes.prop_cycle":  plt.cycler(color=_CYCLE),
        "legend.frameon":   True,
        "legend.facecolor": g["bg1"],
        "legend.edgecolor": g["bg3"],
        "font.size":        10,
        "axes.titlesize":   11,
        "figure.dpi":       130,
    })


# ============================================================== module plot
def _segment_mode_xy(seg, mode, scale):
    """Undeformed and deformed polylines of one segment.

    W lives at stations (iw[1:-1]); V at half-stations is averaged onto
    stations (the reverse of the element-midpoint interpolation, [B4]
    Eq. 87) so both can be drawn at the same s-locations.  The plotted
    deformation is the cross-section-plane part of the mode,
    d = V t + W n ([B4] Sec. 1.4 displacement decomposition)."""
    N = seg.n_sta
    s = np.linspace(0.0, 1.0, N)
    y = seg.p0[0] + (seg.p1[0] - seg.p0[0]) * s
    z = seg.p0[1] + (seg.p1[1] - seg.p0[1]) * s
    W = mode[seg.iw[1:-1]]
    Vh = mode[seg.iv]                       # N+1 half-station values
    V = 0.5 * (Vh[:-1] + Vh[1:])            # averaged to stations
    t, n = seg.tangent, seg.normal
    yd = y + scale * (V * t[0] + W * n[0])
    zd = z + scale * (V * t[1] + W * n[1])
    return (y, z), (yd, zd)


def plot_module(model, mode, m_crit, curve, Ncr, path):
    """Two-panel figure: (left) module cross-section, staggered mesh, and
    critical buckling mode; (right) the lambda(m) curve minimized per
    [B4] Sec. 5.2."""
    apply_theme()
    g = GRUVBOX
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 4.2), width_ratios=[1.15, 1.0])

    # ---- panel 1: cross-section + mode
    span = max(max(abs(seg.p0[i]) + abs(seg.p1[i]) for seg in model.segments)
               for i in (0, 1))
    if mode is not None:
        wmax = max(float(np.max(np.abs(mode[seg.iw[1:-1]])))
                   for seg in model.segments) or 1.0
        scale = 0.12 * span / wmax
    else:
        scale = 0.0
    for seg in model.segments:
        (y, z), (yd, zd) = _segment_mode_xy(
            seg, mode if mode is not None else np.zeros(model.ndof), scale)
        ax1.plot(y, z, color=g["fg2"], lw=2.6, solid_capstyle="round",
                 zorder=2)
        # staggered mesh markers: W stations (dots), U/V half-stations (x)
        ax1.plot(y, z, ls="none", marker="o", ms=3.4, mfc=g["blue"],
                 mec=g["blue"], zorder=3)
        ym = 0.5 * (y[:-1] + y[1:]); zm = 0.5 * (z[:-1] + z[1:])
        ax1.plot(ym, zm, ls="none", marker="x", ms=3.4, mew=1.1,
                 color=g["orange"], zorder=3)
        if mode is not None:
            ax1.plot(yd, zd, color=g["red_n"], lw=1.6, ls="--", zorder=4)
    ax1.plot([], [], color=g["fg2"], lw=2.6, label="module cross-section")
    ax1.plot([], [], ls="none", marker="o", ms=4, color=g["blue"],
             label="W stations")
    ax1.plot([], [], ls="none", marker="x", ms=4, color=g["orange"],
             label="U,V half-stations")
    if mode is not None:
        ax1.plot([], [], color=g["red_n"], lw=1.6, ls="--",
                 label=f"buckling mode (m={m_crit})")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_xlabel("y  [cross-section]")
    ax1.set_ylabel("z")
    ax1.set_title("Discretized module — BOSOR4-type staggered mesh")
    ax1.legend(loc="best", fontsize=8)

    # ---- panel 2: lambda(m)
    ms = [c[0] for c in curve]
    ls = [c[1] for c in curve]
    finite = [(a, b) for a, b in zip(ms, ls) if math.isfinite(b)]
    if finite:
        mf, lf = zip(*finite)
        ax2.plot(mf, lf, color=g["blue"], lw=1.8, marker="o", ms=3.5,
                 mfc=g["bg0"])
        ax2.plot([m_crit], [Ncr], marker="v", ms=9, color=g["red_n"],
                 ls="none", label=f"minimum: m={m_crit}", zorder=5)
        ax2.axhline(Ncr, color=g["red_n"], lw=0.9, ls=":")
    ax2.set_xlabel("axial half-waves m")
    ax2.set_ylabel("critical running load  $N_x$  [force/width]")
    ax2.set_title("Eigenvalue vs half-wave count  [B4 §5.2]")
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================= margins plot
def plot_margins(case_margins: Sequence[Tuple[str, list]], path,
                 max_bars: int = 12):
    """Horizontal-bar margin summary, one panel per load case.  Bars are
    clipped for display at +2.0 (a margin of +200%) so the near-critical
    constraints stay readable; clipped bars are annotated with their true
    value.  Negative margins in Gruvbox red, positive in aqua."""
    apply_theme()
    g = GRUVBOX
    ncase = len(case_margins)
    fig, axes = plt.subplots(ncase, 1,
                             figsize=(9.2, 0.5 + 2.6 * ncase),
                             squeeze=False)
    CLIP = 2.0
    for ax, (name, margins) in zip(axes[:, 0], case_margins):
        ms = sorted(margins, key=lambda m: m.value)[:max_bars]
        labels = [m.label if len(m.label) <= 58 else m.label[:55] + "..."
                  for m in ms][::-1]
        vals = [m.value for m in ms][::-1]
        shown = [min(v, CLIP) for v in vals]
        colors = [g["red_n"] if v < 0 else g["aqua_n"] for v in vals]
        ypos = np.arange(len(vals))
        ax.barh(ypos, shown, color=colors, edgecolor=g["fg3"], lw=0.6,
                height=0.62)
        for y, v, s in zip(ypos, vals, shown):
            if v > CLIP:
                ax.annotate(f"{v:+.2g}", (s, y), xytext=(4, 0),
                            textcoords="offset points", va="center",
                            fontsize=8, color=g["fg2"])
        ax.axvline(0.0, color=g["fg1"], lw=1.1)
        ax.set_yticks(ypos, labels=labels, fontsize=8)
        ax.set_xlabel("margin of safety  (MS = allowable/applied − 1)")
        ax.set_title(name, loc="left")
        ax.set_xlim(min(-0.25, min(shown) - 0.1), CLIP * 1.12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
