"""Shared helpers for Chapter 4 figure scripts (not itself a figure script)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="6C3483")

# Same soft terrain colormap as Chapter 2 (low = pale, high = accent).
TERRAIN = LinearSegmentedColormap.from_list(
    "lm_terrain", ["#F4F1F8", "#D9CCE6", "#B39BCB", "#8A63A8", "#6C3483", "#3F1D4F"])


def clean3d(ax):
    """Light, quiet 3-D axes: no panes, no grid, faint axis lines."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = (1, 1, 1, 0)
        axis.line.set_color("#AAAAAA")
        axis.line.set_linewidth(0.6)
    ax.tick_params(labelsize=6.5, pad=-2, colors="#777777")


def bare3d(ax):
    """3-D axes with nothing but the surface."""
    clean3d(ax)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.line.set_color((1, 1, 1, 0))


def arrow(ax, start, end, color, lw=1.6, alpha=1.0, z=5, hw=0.28, hl=0.55):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, alpha=alpha,
                                shrinkA=0, shrinkB=0), zorder=z)


def frame(ax, color="#BBBBBB"):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(color); s.set_linewidth(0.5)
