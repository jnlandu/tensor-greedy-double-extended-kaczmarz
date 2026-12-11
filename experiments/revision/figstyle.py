"""
figstyle.py — one plotting style for all figures of the paper.

Figures are drawn at their printed size (text width of sn-jnl: 372 pt = 5.15 in),
with LaTeX (Computer Modern) text at 8 pt, so that the fonts match the paper and
nothing is rescaled by \\includegraphics. Line plots are saved as PDF (vector).

Colours: the first six slots of a validated categorical palette, in fixed order,
assigned once per method (never by rank). Four of them are below 3:1 contrast on
white, so every series also has its own marker and line style, and a legend.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXTWIDTH = 372.0 / 72.27          # inches
SUB = 0.48 * TEXTWIDTH             # one subfigure of width 0.48\linewidth

# categorical slots 1..6 (validated: scripts/validate_palette.js, light mode)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e3e3e3"

METHODS = ["TREK", "TREBK", "TREGBK", "TREABK", "TGDBEK"]
STYLE = {
    "TGDBEK":  dict(color=SLOTS[0], linestyle="-",  marker="o", zorder=5),
    "TREK":    dict(color=SLOTS[1], linestyle="--", marker="s", zorder=3),
    "TREBK":   dict(color=SLOTS[2], linestyle="-.", marker="^", zorder=3),
    "TREGBK":  dict(color=SLOTS[3], linestyle=(0, (5, 1.5, 1, 1.5, 1, 1.5)), marker="v",
                    zorder=3),
    "TREABK":  dict(color=SLOTS[4], linestyle=":",  marker="D", zorder=3),
    "TGDBEAK": dict(color=SLOTS[5], linestyle=(0, (3, 1)), marker="P", zorder=4),
}


def use():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.which": "major",
        "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.1, "lines.markersize": 3.2,
        "lines.markeredgewidth": 0.0,
        "legend.frameon": False, "legend.handlelength": 2.6,
        "legend.borderaxespad": 0.3, "legend.columnspacing": 1.2,
        "axes.titlepad": 3, "axes.labelpad": 2,
        "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def line(ax, x, y, method, every=None, label=None, **kw):
    st = dict(STYLE[method]); st.update(kw)
    y = np.asarray(y, float)
    n = len(y)
    if every is None:
        every = max(1, n // 10)
    if isinstance(every, int) and n > 1:
        # stagger the markers of the different methods so that they do not overlap
        off = METHODS.index(method) * max(1, every // 5) if method in METHODS else 0
        every = (min(off, max(n - 1, 0)), every)
    return ax.plot(x, y, label=method if label is None else label, markevery=every, **st)


def tol_line(ax, tol):
    ax.axhline(tol, color=INK, linestyle=(0, (1, 2)), linewidth=0.7, zorder=1)


def legend_top(fig, axes, ncol=5, y=1.0):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
               handlelength=3.0)
