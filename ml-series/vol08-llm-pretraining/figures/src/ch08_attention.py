"""Chapter 8: attention patterns of the toy model's previous-token head (1.1)
and an induction head (2.2) on one sequence of 12 distinct random tokens
repeated twice.  Tokens are drawn as letters A-X (V = 24)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch08_toylib as tl

lm.setup(accent="4A235A")
p, log, snaps = tl.load()
half = 12
x = tl.repeated_random(np.random.default_rng(11), 1, half)
_, c = tl.forward(p, x)
letters = [chr(ord("A") + int(t)) for t in x[0]]
n = 2 * half

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 3.35))
titles = {(0, 0): "(a) head 1.1: previous-token head", (1, 1): "(b) head 2.2: induction head"}
for ax, h in zip(axes, [(0, 0), (1, 1)]):
    Am = c["A"][h][0]
    Am = np.where(np.tril(np.ones((n, n))) > 0, Am, np.nan)
    im = ax.imshow(Am, cmap=lm.cmap(), vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(letters, fontsize=6.5); ax.set_yticklabels(letters, fontsize=6.5)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(half - 0.5, color=lm.GOLD, lw=0.8)
    ax.axvline(half - 0.5, color=lm.GOLD, lw=0.8)
    ax.set_title(titles[h], fontsize=9, loc="left")
    ax.set_xlabel("key position (attended to)", fontsize=8)
axes[0].set_ylabel("query position (attending)", fontsize=8)
# outline the cells where each mechanism *should* put its weight
from matplotlib.patches import Rectangle
for t in range(1, n):
    axes[0].add_patch(Rectangle((t - 1 - 0.5, t - 0.5), 1, 1, fill=False, ec=lm.CORAL, lw=0.5))
for t in range(half, n):
    axes[1].add_patch(Rectangle((t - half + 1 - 0.5, t - 0.5), 1, 1, fill=False, ec=lm.CORAL, lw=0.5))
axes[1].annotate("first half: nothing\nto copy, so it\nrests on itself", xy=(6.3, 6), xytext=(13.2, 0.4), va="top",
                 fontsize=7.5, color=lm.INK,
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color=lm.INK, shrinkB=2))
axes[1].annotate("second half: attends\nto the token after\nthe previous\noccurrence", xy=(4.7, 15.9),
                 xytext=(13.2, 5.0), va="top", fontsize=7.5, color=lm.INK,
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color=lm.INK, shrinkB=2))
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("attention weight", fontsize=8)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch08_attention")
