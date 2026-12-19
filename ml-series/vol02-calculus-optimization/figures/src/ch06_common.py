"""Shared helpers for Chapter 6 figure scripts (not itself a figure script)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="6C3483")

# Soft terrain colormap shared with Chapters 2 and 4 (low = pale, high = accent).
TERRAIN = LinearSegmentedColormap.from_list(
    "lm_terrain", ["#F4F1F8", "#D9CCE6", "#B39BCB", "#8A63A8", "#6C3483", "#3F1D4F"])
FEAS = "#E9F3EC"      # pale green fill for feasible regions
FEAS_EDGE = lm.GREEN

# The chapter's running example: nearest point on the unit circle/disk to a.
A = np.array([2.0, 1.0])
S5 = np.sqrt(5.0)
XSTAR = A / S5                 # constrained minimiser on circle and disk
MUSTAR = S5 - 1.0              # its multiplier


def clean3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = (1, 1, 1, 0)
        axis.line.set_color((1, 1, 1, 0))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def arrow(ax, start, end, color, lw=1.5, z=6, hw=0.25, hl=0.5, alpha=1.0, ls="-"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, alpha=alpha, linestyle=ls,
                                shrinkA=0, shrinkB=0), zorder=z)


def label(ax, xy, text, color=lm.INK, size=8, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    t = ax.text(*xy, text, color=color, fontsize=size, **kw)
    return t


def white_halo(t, w=2.5):
    import matplotlib.patheffects as pe
    t.set_path_effects([pe.withStroke(linewidth=w, foreground="white")])
    return t
