"""Chapter 2 (margin): small kernels cannot reach the bandwidth roof.

Illustrative model, not a measurement: an element-wise kernel moving Q
bytes takes t = t0 + Q / B, with a fixed per-kernel overhead t0 = 5 us
(launch and bookkeeping; real values vary, typically a few microseconds)
and B = 2 TB/s.  Plotted: achieved bandwidth Q / t versus Q.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
B, t0 = 2.0e12, 5e-6
Q = np.logspace(3, 10, 300)
bw = Q / (t0 + Q / B)
fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.55))
ax.axhline(2.0, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.plot(Q, bw / 1e12, color=lm.CORAL, lw=1.6)
ax.set_xscale("log")
ax.set_xticks([1e3, 1e6, 1e9])
ax.set_xticklabels(["1 KB", "1 MB", "1 GB"], fontsize=7)
ax.set_yticks([0, 1, 2])
ax.tick_params(labelsize=7)
ax.minorticks_off()
ax.set_ylim(0, 2.3)
ax.set_xlabel("bytes moved by the kernel", fontsize=7)
ax.set_ylabel("achieved TB/s", fontsize=7)
ax.text(1.5e3, 2.07, "roof: 2 TB/s", fontsize=7, color=lm.GRAY, va="bottom")
Qh = B * t0
ax.plot([Qh], [1.0], "o", ms=3, color=lm.CORAL)
ax.text(Qh * 0.6, 1.0, "half the roof\nat 10 MB", fontsize=7, color=lm.CORAL,
        ha="right", va="center")
lm.save(fig, __file__, "ch02_overhead")
