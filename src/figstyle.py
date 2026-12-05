import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
FAMILY = "Liberation Serif"
INK, NAVY, RED, GREY, MID = "#111111", "#1f3f73", "#a8372b", "#6b6b6b", "#b5b5b5"
def setup(base=11):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FAMILY, "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base, "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5,
        "legend.fontsize": base - 1, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.top": True, "ytick.right": True, "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "legend.frameon": False, "lines.solid_capstyle": "butt"})
def panel(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left")
