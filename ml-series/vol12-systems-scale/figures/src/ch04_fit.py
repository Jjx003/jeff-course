"""Chapter 4 (opening): what fits where.

Memory needed just to hold a model, as a function of its parameter count N:
  running it (inference) in bf16:            2 bytes/parameter
  training it with mixed-precision Adam:    16 bytes/parameter (weights 2,
      gradients 2, fp32 master 4, Adam m 4, Adam v 4)
Activations, workspace and the KV cache are NOT included (they come on top).
GB = 1e9 bytes. Horizontal lines: a 24 GB consumer card and an 80 GB
data-centre GPU (A100/H100 80GB).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
N = np.logspace(8, 12, 200)
fig, ax = lm.figure("text", aspect=0.66)

for cap, lab in [(24, "24 GB  (a gaming GPU)"), (80, "80 GB  (an A100 or H100)")]:
    ax.axhline(cap, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(1.12e8, cap * 1.08, lab, fontsize=7.6, color="#666666", va="bottom")

ax.loglog(N, 2 * N / 1e9, color=lm.BLUE, zorder=3)
ax.loglog(N, 16 * N / 1e9, color=lm.CORAL, zorder=3)
ax.text(2.2e10, 6.0, "running it\n(2 bytes per parameter)",
        color=lm.BLUE, fontsize=8, ha="left", va="top")
ax.text(4.0e10, 16 * 4.0e10 / 1e9 * 2.6, "training it with Adam\n(16 bytes per parameter)",
        color=lm.CORAL, fontsize=8, ha="right", va="bottom")

# the 7B example
n7 = 7e9
ax.plot([n7], [2 * n7 / 1e9], "o", color=lm.BLUE, ms=5, zorder=4)
ax.plot([n7], [16 * n7 / 1e9], "o", color=lm.CORAL, ms=5, zorder=4)
ax.annotate("", xy=(n7, 16 * n7 / 1e9 * 0.86), xytext=(n7, 2 * n7 / 1e9 * 1.17),
            arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.0), zorder=2)
ax.text(n7 * 1.25, 2 * n7 / 1e9 * 0.8, "14 GB", color=lm.BLUE, fontsize=7.8, ha="left", va="top")
ax.text(n7 / 1.25, 16 * n7 / 1e9 * 1.2, "112 GB", color=lm.CORAL, fontsize=7.8, ha="right", va="bottom")
ax.text(n7 * 1.12, np.sqrt(2 * 16) * n7 / 1e9 * 0.9, "$\\times 8$", color=lm.ACCENT,
        fontsize=8.5, ha="left", va="center")
ax.text(n7, 0.24, "7B", color=lm.ACCENT, fontsize=7.8, ha="center", va="bottom")
ax.plot([n7, n7], [0.36, 2 * n7 / 1e9 * 0.8], color=lm.ACCENT, lw=0.6, ls=":", zorder=1)
ax.set_xlim(1e8, 1e12)
ax.set_ylim(0.15, 2.5e4)
ax.set_xticks([1e8, 1e9, 1e10, 1e11, 1e12])
ax.set_xticklabels(["100M", "1B", "10B", "100B", "1T"])
ax.set_yticks([1, 10, 100, 1000, 10000])
ax.set_yticklabels(["1 GB", "10 GB", "100 GB", "1 TB", "10 TB"])
ax.set_xlabel("parameters $N$")
ax.set_ylabel("memory for the model alone")
ax.minorticks_off()
lm.save(fig, __file__, "ch04_fit")
