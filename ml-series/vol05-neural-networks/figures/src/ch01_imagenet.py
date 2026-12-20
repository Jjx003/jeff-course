"""Chapter 1: winning top-5 error in the ImageNet (ILSVRC) classification
challenge, 2010-2015, as published by the challenge organisers (Russakovsky
et al., 2015) and the winning teams.  Rounded to one decimal place.
The 2012 runner-up (the best entry not using a deep network) is shown too."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
YEARS = [2010, 2011, 2012, 2013, 2014, 2015]
ERR = [28.2, 25.8, 15.3, 11.7, 6.7, 3.6]          # winning top-5 error, %
WHO = ["NEC-UIUC", "XRCE", "AlexNet", "Clarifai", "GoogLeNet", "ResNet"]
DEEP = [False, False, True, True, True, True]
RUNNER_UP_2012 = 26.2

fig, ax = lm.figure("text", aspect=0.5)
x = np.arange(len(YEARS))
cols = [lm.ACCENT if d else lm.GRAY for d in DEEP]
ax.bar(x, ERR, width=0.62, color=cols, alpha=0.9, zorder=3)
# the 2012 runner-up, drawn as a hollow bar beside AlexNet
ax.bar(2 + 0.36, RUNNER_UP_2012, width=0.2, facecolor="white", edgecolor=lm.GRAY,
       lw=1.0, ls=(0, (2, 1)), zorder=3)
for xi, e, w in zip(x, ERR, WHO):
    ax.text(xi, e + 0.8, f"{e:.1f}%", ha="center", va="bottom", fontsize=7.8,
            color=lm.ACCENT if DEEP[xi] else "#555555")
    ax.text(xi, -1.4, w, ha="center", va="top", fontsize=7.2, color="#555555")
lm.annotate(ax, "2012 runner-up\n(no deep net)", xy=(2.38, 26.5),
            xytext=(2.95, 31.0), color="#555555", va="center")
# the gap between the runner-up and AlexNet
gx = 2.6
ax.annotate("", xy=(gx, ERR[2]), xytext=(gx, RUNNER_UP_2012), zorder=4,
            arrowprops=dict(arrowstyle="<|-|>", color=lm.CORAL, lw=1.0, shrinkA=0, shrinkB=0,
                            mutation_scale=7))
for yy in (ERR[2], RUNNER_UP_2012):
    ax.plot([gx - 0.06, gx + 0.06], [yy, yy], color=lm.CORAL, lw=1.0, zorder=4)
ax.text(gx + 0.12, 21.0, "10.9-point\ngap", ha="left", va="center", fontsize=7.8,
        color=lm.CORAL)
ax.text(0.62, 34.8, "hand-engineered features", ha="center", va="center", fontsize=8,
        color="#555555")
ax.text(4.5, 15.5, "deep convolutional\nnetworks", ha="center", va="center", fontsize=8,
        color=lm.ACCENT)
ax.set_xticks(x); ax.set_xticklabels([str(y) for y in YEARS])
ax.tick_params(axis="x", pad=13, length=0)
ax.set_ylabel("winning top-5 error (%)")
ax.set_ylim(0, 37.5); ax.set_xlim(-0.55, 5.6)
ax.spines["bottom"].set_visible(False)
lm.save(fig, __file__, "ch01_imagenet")
