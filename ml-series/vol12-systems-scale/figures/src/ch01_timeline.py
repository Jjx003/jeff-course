"""Chapter 1: from graphics cards to deep learning, a timeline.

Events (year, label, lane, height).  Lane +1 = graphics hardware & software
(above the axis), -1 = machine learning (below).  All dates are well
documented: product launches, paper publication years, library releases.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
EVENTS = [
    (1999, "GeForce 256 sold\nas \u201cthe first GPU\u201d", +1, 0.45, lm.BLUE),
    (2001, "programmable\npixel shaders", +1, 1.65, lm.BLUE),
    (2004, "Brook for GPUs\n(Buck et al.)", +1, 0.45, lm.GREEN),
    (2006, "GeForce 8800:\nunified cores;\nCUDA announced", +1, 1.65, lm.BLUE),
    (2007, "CUDA\nreleased", +1, 0.45, lm.GREEN),
    (2014, "cuDNN\nlibrary", +1, 0.45, lm.GREEN),
    (2016, "Google\nreveals TPU", +1, 1.65, lm.BLUE),
    (2017, "V100:\ntensor cores", +1, 0.45, lm.BLUE),
    (2020, "A100: TF32,\nBF16", +1, 1.65, lm.BLUE),
    (2022, "H100:\nFP8", +1, 0.45, lm.BLUE),
    (2009, "Raina, Madhavan & Ng:\ndeep belief nets on GPUs", -1, 0.7, lm.CORAL),
    (2010, "Cire\u015fan et al.: big\nMLP on GPUs, MNIST", -1, 1.75, lm.CORAL),
    (2012, "AlexNet, trained on\ntwo GTX 580s", -1, 1.0, lm.CORAL),
    (2017, "Transformer", -1, 0.7, lm.CORAL),
    (2022, "ChatGPT", -1, 0.7, lm.CORAL),
]
fig, ax = lm.figure("wide", aspect=0.38)
ax.axhline(0, color=lm.ACCENT, lw=1.4, zorder=2)
for yr in range(1998, 2024):
    big = yr % 5 == 0
    ax.plot([yr, yr], [-0.08 if big else -0.04, 0.08 if big else 0.04], color=lm.ACCENT,
            lw=0.9 if big else 0.5)
    if big:
        ax.text(yr, -0.2, str(yr), ha="center", va="top", fontsize=7.5, color="#555555",
                zorder=4, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
# labels that would collide with a neighbour's stem hang to one side
HA = {(2009, -1): "right", (2012, -1): "left"}
for yr, lab, lane, h, col in EVENTS:
    y = lane * h
    ax.plot([yr, yr], [0, y - lane * 0.08], color=col, lw=0.7, alpha=0.7, zorder=1)
    ax.plot([yr], [0], "o", ms=4, color=col, mec="white", mew=0.6, zorder=3)
    ha = HA.get((yr, lane), "center")
    ax.text(yr + {"right": 0.25, "left": -0.25}.get(ha, 0), y, lab, ha=ha,
            va="bottom" if lane > 0 else "top", fontsize=7.1, color=col, linespacing=1.05)
ax.text(1997.6, 2.75, "graphics hardware and GPU software", fontsize=7.8,
        color="#555555", ha="left", style="italic")
ax.text(1997.6, -2.55, "machine learning on GPUs", fontsize=7.8, color="#555555",
        ha="left", style="italic")
ax.set_xlim(1997.3, 2023.7)
ax.set_ylim(-2.65, 3.1)
ax.axis("off")
lm.save(fig, __file__, "ch01_timeline")
