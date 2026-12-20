"""Chapter 1: a whole generative model on an index card (Figure ch01_indexcard).

The 16 black-and-white 2x2 images of Example ch01-tiny.  The four stripe
images (top row, bottom row, left column, right column black) get
probability 0.2 each; the other 12 share the remaining 0.2 equally.
(a) the table of 16 probabilities, each bar labelled by its image;
(b) the running total (cumulative distribution) used for inverse-CDF
    sampling, with one draw u = 0.53 traced to the image it selects.
Everything is exact; no randomness except the single fixed u.
"""
import sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import ListedColormap, Normalize
import lmstyle as lm

lm.setup(accent="C2185B")
BW = ListedColormap(["#FFFFFF", "#2B2420"])

stripes = [np.array([[1, 1], [0, 0]]), np.array([[0, 0], [1, 1]]),
           np.array([[1, 0], [1, 0]]), np.array([[0, 1], [0, 1]])]
others = []
for bits in itertools.product([0, 1], repeat=4):
    im = np.array(bits).reshape(2, 2)
    if not any((im == s).all() for s in stripes):
        others.append(im)
# put the two checkerboards first among the "others" so they are easy to find
others.sort(key=lambda im: (not ((im == [[1, 0], [0, 1]]).all() or (im == [[0, 1], [1, 0]]).all()), im.sum()))
images = stripes + others
p = np.array([0.2] * 4 + [0.2 / 12] * 12)
assert abs(p.sum() - 1) < 1e-12 and len(images) == 16
cum = np.cumsum(p)
u = 0.53
k = int(np.searchsorted(cum, u, side="right"))
print("u =", u, "selects image", k, "cum before/after", cum[k - 1], cum[k])

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.15),
                        gridspec_kw=dict(width_ratios=[1, 1], wspace=0.22))
x = np.arange(16)


def thumbs(ax, y, highlight=None):
    for i, im in enumerate(images):
        oi = OffsetImage(im, cmap=BW, norm=Normalize(0, 1), zoom=3.6, interpolation="nearest")
        ec = lm.ACCENT if i == highlight else "#9a9a9a"
        ab = AnnotationBbox(oi, (i, y), xycoords=("data", "axes fraction"), frameon=True,
                            pad=0.06, box_alignment=(0.5, 1.0), annotation_clip=False,
                            bboxprops=dict(ec=ec, lw=1.3 if i == highlight else 0.5))
        ax.add_artist(ab)


ax = axs[0]
ax.bar(x, p, width=0.72, color=[lm.ACCENT] * 4 + [lm.GRAY] * 12, alpha=0.85)
ax.set_xlim(-0.7, 15.7); ax.set_ylim(0, 0.24)
ax.set_xticks([]); ax.set_yticks([0, 0.1, 0.2])
ax.set_ylabel("probability", labelpad=1)
thumbs(ax, -0.03)
ax.text(-0.35, 0.208, "four stripes: 0.2 each", ha="left", va="bottom", fontsize=7.5, color=lm.ACCENT)
ax.text(9.5, 0.03, "twelve others: 0.2/12 each", ha="center", va="bottom", fontsize=7.5, color="#555555")
ax.set_title("(a) the whole model: 16 numbers that add to 1", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
cols = [lm.ACCENT] * 4 + [lm.GRAY] * 12
ax.bar(x, p, bottom=cum - p, width=0.72, color=cols, alpha=0.35)
ax.bar([k], [p[k]], bottom=[cum[k] - p[k]], width=0.72, color=lm.ACCENT, alpha=0.9)
ax.stairs(cum, np.arange(17) - 0.5, color=lm.INK, lw=0.9, baseline=None)
ax.axhline(u, color=lm.BLUE, lw=0.9, ls="--")
ax.text(15.6, u + 0.025, f"draw $u = {u}$", fontsize=7.5, color=lm.BLUE, va="bottom", ha="right")
ax.set_xlim(-0.7, 15.7); ax.set_ylim(0, 1.05)
ax.set_xticks([]); ax.set_yticks([0, 0.5, 1])
ax.set_ylabel("running total", labelpad=1)
thumbs(ax, -0.03, highlight=k)
lm.annotate(ax, "first image whose running\ntotal exceeds $u$: the sample", (k + 0.4, cum[k] - 0.1), (4.6, 0.17), color=lm.INK)
ax.set_title("(b) sampling: walk the running total", fontsize=8.5, loc="left", pad=3)
fig.subplots_adjust(bottom=0.2)
lm.save(fig, __file__, "ch01_indexcard")
