"""Chapter 4, Section 5: memory beyond the GPU -- capacity vs. bandwidth.

Rough, order-of-magnitude ranges as seen from ONE GPU in a typical
2022-2024 training server (published specs, rounded):
  own HBM:            80-141 GB,   2-4.8 TB/s   (A100 80GB ... H200)
  neighbouring GPUs:  ~0.5 TB over NVLink, ~0.45 TB/s per direction (H100)
  host CPU DRAM:      0.25-2 TB,   32-64 GB/s over PCIe 4.0/5.0 x16
  NVMe SSDs:          4-30 TB,     3-25 GB/s (one drive to several)
Diagonal lines: time to read the whole tier once = capacity / bandwidth.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import lmstyle as lm

lm.setup(accent="424949")
fig, ax = lm.figure("text", aspect=0.7)
tiers = [  # name, (cap lo, hi) GB, (bw lo, hi) GB/s, colour, label pos, ha
    ("the GPU's own HBM", (80, 141), (2000, 4800), lm.CORAL, (165, 3100), "left"),
    ("other GPUs in the server\n(NVLink; Chapter 5)", (450, 650), (380, 520), lm.PURPLE, (750, 600), "left"),
    ("CPU memory\n(over PCIe)", (250, 2000), (32, 64), lm.BLUE, (265, 110), "left"),
    ("NVMe SSDs", (4000, 30000), (3, 25), lm.GOLD, (3600, 8.5), "right"),
]
for name, (c0, c1), (b0, b1), col, (lx, ly), ha in tiers:
    ax.add_patch(plt.Rectangle((c0, b0), c1 - c0, b1 - b0, facecolor=col, alpha=0.35,
                               edgecolor=col, lw=1.2, zorder=3))
    ax.text(lx, ly, name, color=col if col != lm.GOLD else "#9a7414", fontsize=8,
            ha=ha, va="center", zorder=4)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(20, 1e5); ax.set_ylim(1, 2e4)
ax.set_xticks([100, 1000, 10000, 100000])
ax.set_xticklabels(["100 GB", "1 TB", "10 TB", "100 TB"])
ax.set_yticks([1, 10, 100, 1000, 10000])
ax.set_yticklabels(["1 GB/s", "10 GB/s", "100 GB/s", "1 TB/s", "10 TB/s"])
ax.minorticks_off()
ax.set_xlabel("capacity")
ax.set_ylabel("bandwidth to the GPU")
# iso-time lines (drawn after limits are set so label angles are right)
C = np.logspace(1, 5.2, 50)
fig.canvas.draw()
p1 = ax.transData.transform((100, 100)); p2 = ax.transData.transform((1000, 1000))
ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
for tsec, lab, x in [(0.01, "10 ms", 95), (1, "1 s", 9000), (100, "100 s", 55000),
                     (10000, "3 hours", 98000)]:
    ax.plot(C, C / tsec, color="#BBBBBB", lw=0.7, ls=(0, (4, 3)), zorder=1)
    below = tsec > 1000          # keep the last label clear of the NVMe box
    ax.text(x, x / tsec * (0.88 if below else 1.12), f"read it all in {lab}", fontsize=7.2,
            color="#888888", rotation=ang, rotation_mode="anchor", ha="right",
            va="top" if below else "bottom")
ax.annotate("", xy=(140, 115), xytext=(28, 700),
            arrowprops=dict(arrowstyle="-|>", color="#999999", lw=0.9))
q1 = ax.transData.transform((28, 700)); q2 = ax.transData.transform((140, 115))
ang2 = np.degrees(np.arctan2(q2[1] - q1[1], q2[0] - q1[0]))
ax.text(36, 900, "bigger, but slower", fontsize=7.6, color="#777777", rotation=ang2,
        rotation_mode="anchor", ha="left", va="bottom")
lm.save(fig, __file__, "ch04_hierarchy")
