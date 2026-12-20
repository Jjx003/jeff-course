"""Chapter 1: memory coalescing.

Model: the 32 threads of a warp each load one 4-byte float, thread k from
address base + 4*s*k (base 128-byte aligned, stride s in floats).  Memory
is delivered in 32-byte sectors; a sector is fetched if any thread needs a
byte in it.  Efficiency = bytes the warp asked for / bytes fetched.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
WARP, WORD, SECTOR = 32, 4, 32
WPS = SECTOR // WORD                    # floats per sector


def sectors(stride, offset=0):
    addr = WORD * (offset + stride * np.arange(WARP))
    return np.unique(addr // SECTOR), addr


def efficiency(stride, offset=0):
    secs, _ = sectors(stride, offset)
    return WARP * WORD / (len(secs) * SECTOR)


assert efficiency(1) == 1 and efficiency(2) == 0.5 and efficiency(32) == 0.125
assert abs(efficiency(1, offset=1) - 0.8) < 1e-12

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.55))
gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.42)
ax = fig.add_subplot(gs[0])
rows = [(1, "stride 1"), (2, "stride 2"), (8, "stride 8")]
cell = 1.0 / 8                             # width of one float in "sector units"
GAP = 1.45
for r, (s, lab) in enumerate(rows):
    y = (len(rows) - 1 - r) * GAP
    secs, addr = sectors(s)
    words = set((addr // WORD).tolist())
    nsec = len(secs)
    for j in range(nsec):
        sec = secs[j]
        x0 = j * 1.0
        ax.add_patch(Rectangle((x0 + 0.06, y), 0.88, 0.7, facecolor="#E9EBEE",
                               edgecolor="#B5B9BF", lw=0.5))
        for wv in range(WPS):
            if sec * WPS + wv in words:
                ax.add_patch(Rectangle((x0 + 0.06 + wv * 0.88 / WPS, y), 0.88 / WPS, 0.7,
                                       facecolor=lm.CORAL, edgecolor="none"))
    ax.text(0.06, y + 0.82, f"{lab}:", ha="left", va="bottom", fontsize=7.8,
            fontweight="bold")
    ax.text(4.4, y + 0.82,
            f"{nsec} sectors, {nsec*SECTOR} bytes fetched, {efficiency(s):.1%} useful",
            ha="left", va="bottom", fontsize=7.6, color=lm.ACCENT)
ax.set_xlim(-0.1, 32.1)
ax.set_ylim(-0.75, (len(rows) - 1) * GAP + 1.25)
ax.axis("off")
ax.set_title("(a) one warp loads 32 floats = 128 useful bytes", loc="left", fontsize=8.3,
             pad=2, x=0.0)
ax.text(0.06, -0.2, "each box: one 32-byte sector (8 floats);  coral: a float some thread asked for",
        fontsize=7, color="#777777", va="top")

ax = fig.add_subplot(gs[1])
ss = np.arange(1, 33)
eff = [efficiency(s) for s in ss]
ax.plot(ss, eff, color=lm.ACCENT, lw=1.0, alpha=0.6)
ax.plot(ss, eff, "o", ms=3, color=lm.ACCENT, mec="white", mew=0.5)
ax.plot([1], [efficiency(1, 1)], "D", ms=4, color=lm.GOLD, zorder=4)
lm.annotate(ax, "stride 1 but shifted by one\nfloat: 5 sectors, 80%", xy=(1.25, 0.8),
            xytext=(4.5, 0.72), color=lm.WARN)
lm.annotate(ax, "every thread in its own sector: 12.5%", xy=(16, 0.125),
            xytext=(14, 0.42), color=lm.CORAL)
ax.set_xlim(0, 33)
ax.set_ylim(0, 1.08)
ax.set_xticks([1, 2, 4, 8, 16, 24, 32])
ax.set_xlabel("stride between neighbouring threads (floats)")
ax.set_ylabel("useful / fetched")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("(b) efficiency of the warp's load", loc="left", fontsize=8.3, pad=3)
lm.save(fig, __file__, "ch01_coalesce")
