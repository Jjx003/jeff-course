"""Chapter 8, Section 1: energy per operation, compute vs data movement.

Published estimates for a 45 nm process, from Mark Horowitz's ISSCC 2014
keynote "Computing's energy problem (and what we can do about it)", as
tabulated by Han, Mao & Dally, "Deep Compression" (ICLR 2016), Table 1.
Absolute values differ on modern processes; the ratios are the point.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rows = [  # label, picojoules, kind
    ("32-bit integer add", 0.1, "c"),
    ("32-bit float add", 0.9, "c"),
    ("32-bit register file read", 1.0, "m"),
    ("32-bit integer multiply", 3.1, "c"),
    ("32-bit float multiply", 3.7, "c"),
    ("32-bit read from on-chip SRAM", 5.0, "m"),
    ("32-bit read from off-chip DRAM", 640.0, "d"),
]
col = {"c": lm.ACCENT, "m": "#9AA3AE", "d": lm.CORAL}
fig, ax = lm.figure("text", aspect=0.5)
for k, (lab, e, kind) in enumerate(rows):
    yk = len(rows) - 1 - k
    ax.barh(yk, e - 0.05, height=0.64, color=col[kind], left=0.05)
    rel = e / 0.9
    ax.text(e * 1.15, yk, f"{e:g} pJ", va="center", fontsize=7.8, color=lm.INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xscale("log")
ax.set_xlim(0.05, 4000)
ax.set_xticks([0.1, 1, 10, 100, 1000])
ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
ax.set_xlabel("energy per operation (picojoules, 45 nm process)")
lm.annotate(ax, "about 170$\\times$ a float multiply", xy=(560, 0.3), xytext=(12, 1.9),
            color=lm.CORAL)
lm.save(fig, __file__, "ch08_energy")
