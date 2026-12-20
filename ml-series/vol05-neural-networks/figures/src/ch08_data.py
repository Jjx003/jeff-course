"""Chapter 8: meet the data before touching a model.
SYNTHETIC stand-in for MNIST: font-rendered digits with random distortions
(ch08_common.synth_digits). (a) four random training examples of each class;
(b) histogram of all training pixel values; (c) the average training image."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from matplotlib.colors import LinearSegmentedColormap
from ch08_common import splits

lm.setup(accent="283593")
plt = lm.plt
(Xtr, ytr), _, _ = splits()
ink = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", lm.ACCENT])
print("pixel mean %.4f std %.4f; fraction exactly 0: %.3f; fraction < 0.05: %.3f"
      % (Xtr.mean(), Xtr.std(), (Xtr == 0).mean(), (Xtr < 0.05).mean()))
print("class counts", np.bincount(ytr), "majority share", np.bincount(ytr).max() / len(ytr))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.75))
gs = fig.add_gridspec(1, 3, width_ratios=[2.45, 1.0, 0.82], wspace=0.32)
g0 = gs[0].subgridspec(4, 10, wspace=0.06, hspace=0.06)
rng = np.random.default_rng(1)
for d in range(10):
    idx = rng.choice(np.nonzero(ytr == d)[0], 4, replace=False)
    for r in range(4):
        ax = fig.add_subplot(g0[r, d])
        ax.imshow(Xtr[idx[r]].reshape(28, 28), cmap=ink, vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#DDDDDD"); s.set_linewidth(0.4)
        if r == 0:
            ax.set_title(str(d), fontsize=8.5, pad=2, color=lm.INK)
        if r == 0 and d == 0:
            ax.text(-0.1, 1.75, "(a) four training examples per class", transform=ax.transAxes,
                    fontsize=9.5, ha="left", va="bottom")

a1 = fig.add_subplot(gs[1])
a1.hist(Xtr.ravel(), bins=40, range=(0, 1), color=lm.ACCENT, alpha=0.85, lw=0)
a1.set_yscale("log")
a1.set_xlabel("pixel value")
a1.set_ylabel("count (log scale)")
a1.set_title("(b) pixel values", loc="left")
a1.set_xlim(0, 1)
lm.annotate(a1, "%d%% of pixels\nare (near) blank" % round(100 * (Xtr < 0.05).mean()),
            xy=(0.03, 3e6), xytext=(0.25, 3e5), color=lm.INK)

a2 = fig.add_subplot(gs[2])
a2.imshow(Xtr.mean(0).reshape(28, 28), cmap=ink, interpolation="nearest")
a2.set_xticks([]); a2.set_yticks([])
a2.set_title("(c) average image", loc="left")
for s in a2.spines.values():
    s.set_visible(True); s.set_color("#CCCCCC"); s.set_linewidth(0.5)
lm.save(fig, __file__, "ch08_data")
