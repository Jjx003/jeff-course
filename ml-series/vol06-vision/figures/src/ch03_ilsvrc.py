"""Chapter 3: winning top-5 error in the ImageNet challenge (ILSVRC), 2010-2015.
Numbers are the published top-5 test errors of the winning classification entries
(Russakovsky et al., IJCV 2015, and the 2015 results): 2010 NEC-UIUC 28.2,
2011 XRCE 25.8, 2012 SuperVision/AlexNet 15.3 (runner-up 26.2), 2013 Clarifai 11.7,
2014 GoogLeNet 6.7 (runner-up VGG 7.3), 2015 ResNet (MSRA) 3.6.
Human reference: Karpathy's 5.1% on a sample of test images (Russakovsky et al. 2015)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

years = np.array([2010, 2011, 2012, 2013, 2014, 2015])
err = np.array([28.2, 25.8, 15.3, 11.7, 6.7, 3.6])
names = ["NEC–UIUC", "XRCE", "AlexNet", "Clarifai", "GoogLeNet", "ResNet"]
cnn = np.array([False, False, True, True, True, True])

fig, ax = lm.figure("text", aspect=0.6)
w = 0.62
cols = [lm.ACCENT if c else "#B9BDC4" for c in cnn]
ax.bar(years, err, width=w, color=cols, zorder=3)
# runner-ups as ghost bars
for yr, e, lab in [(2012, 26.2, "runner-up\n26.2"), ]:
    ax.bar(yr + 0.0, e, width=w, facecolor="none", edgecolor="#9AA0A8", lw=0.9, ls=(0, (3, 2)), zorder=2)
for yr, e, n in zip(years, err, names):
    ax.text(yr, e + 0.6, f"{e:.1f}", ha="center", va="bottom", fontsize=8.5,
            color=lm.INK, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.text(yr, -1.2, n, ha="center", va="top", fontsize=7.5, color="#444444")
# gap bracket for 2012
x0 = 2012 + w / 2 + 0.06
ax.annotate("", xy=(x0, 15.3), xytext=(x0, 26.2),
            arrowprops=dict(arrowstyle="<->", color=lm.CORAL, lw=1.0, shrinkA=0, shrinkB=0))
ax.text(x0 + 0.08, 20.75, "10.9 points\nin one year", color=lm.CORAL, fontsize=8, va="center")
ax.text(2012, 26.9, "runner-up 26.2", ha="center", va="bottom", fontsize=7.5, color="#7A7F87")
# human line
ax.axhline(5.1, color=lm.TEAL, lw=1.0, ls=(0, (4, 3)), zorder=1)
ax.text(2009.4, 5.7, "one trained human: 5.1", color=lm.TEAL, fontsize=7.5, va="bottom", zorder=6, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
# hand-engineered vs CNN labels
ax.text(2010.5, 35.2, "hand-engineered features", ha="center", fontsize=8, color="#7A7F87")
ax.text(2013.5, 35.2, "convolutional networks", ha="center", fontsize=8, color=lm.ACCENT)
ax.plot([2009.75, 2011.25], [34.4, 34.4], color="#B9BDC4", lw=1.2)
ax.plot([2011.75, 2015.25], [34.4, 34.4], color=lm.ACCENT, lw=1.2)
# depth labels
for yr, d in [(2012, "8 layers"), (2014, "22 layers"), (2015, "152 layers")]:
    e = err[years == yr][0]
    inside = e > 10
    ax.text(yr, e / 2 if inside else e + 3.6, d, ha="center", va="center", fontsize=7,
            color="white" if inside else lm.ACCENT, rotation=90 if inside else 0)
ax.set_xticks(years)
ax.set_xticklabels([str(y) for y in years])
ax.tick_params(axis="x", length=0, pad=13)
ax.set_ylabel("top-5 error of the winner (%)")
ax.set_ylim(0, 36.5)
ax.set_xlim(2009.25, 2015.6)
ax.spines["bottom"].set_visible(False)
lm.save(fig, __file__, "ch03_ilsvrc")
