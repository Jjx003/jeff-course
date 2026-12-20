"""Chapter 1: warp divergence.

(a)/(b) Which of a warp's 32 lanes are active at each instruction step for
      if (x > 0) { 6-instruction path } else { 2-instruction path }
preceded by one compare and followed by one store.  Data for (a) are random
(seeded); (b) is a warp whose lanes all take the cheap path.
(c) Probability that a warp has to execute both paths when each lane takes
the expensive path independently with probability p: 1 - p^32 - (1-p)^32.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(3)
LANES, A, B = 32, 6, 2           # warp size, slow-path length, fast-path length


def schedule(take_a):
    """rows = steps; 0 masked, 1 common, 2 slow path, 3 fast path."""
    rows, labels = [np.ones(LANES)], ["compare"]
    if take_a.any():
        for k in range(A):
            rows.append(np.where(take_a, 2, 0)); labels.append(f"slow {k+1}")
    if (~take_a).any():
        for k in range(B):
            rows.append(np.where(~take_a, 3, 0)); labels.append(f"fast {k+1}")
    rows.append(np.ones(LANES)); labels.append("store")
    return np.array(rows), labels


take_mixed = rng.random(LANES) < 0.4
take_none = np.zeros(LANES, bool)
cmap = ListedColormap(["#ECEDEF", "#9AA0A6", lm.CORAL, lm.BLUE])

fig = plt.figure(figsize=(lm.WIDTHS["text"], 4.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1, 1],
                      hspace=0.62, wspace=0.12)
for col, (take, title) in enumerate([(take_mixed, "(a) mixed warp: 10 steps"),
                                     (take_none, "(b) uniform warp: 4 steps")]):
    ax = fig.add_subplot(gs[0, col])
    grid, labels = schedule(take)
    full = np.full((10, LANES), np.nan)
    full[:len(grid)] = grid
    ax.imshow(np.ma.masked_invalid(full), cmap=cmap, vmin=-0.5, vmax=3.5,
              aspect="auto", interpolation="nearest")
    for y in range(len(grid) + 1):
        ax.axhline(y - 0.5, color="white", lw=0.8)
    for x in range(LANES + 1):
        ax.axvline(x - 0.5, color="white", lw=0.35)
    ax.set_xlim(-0.5, LANES - 0.5)
    ax.set_ylim(9.5, -0.5)
    ax.set_xticks([0, 8, 16, 24, 31])
    ax.tick_params(labelsize=7, length=2)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.3, pad=3)
    ax.set_xlabel("lane (thread) in the warp", fontsize=7.5, labelpad=1)
    assert f"{len(grid)} steps" in title
    if col == 0:
        ax.text(-1.2, 0, "compare", ha="right", va="center", fontsize=7, color="#666666")
        ax.text(-1.2, 3.5, "slow\npath", ha="right", va="center", fontsize=7, color=lm.CORAL)
        ax.text(-1.2, 7.5, "fast\npath", ha="right", va="center", fontsize=7, color=lm.BLUE)
        ax.text(-1.2, 9, "store", ha="right", va="center", fontsize=7, color="#666666")
    else:
        ax.text(LANES + 0.4, 0, "compare", ha="left", va="center", fontsize=7, color="#666666")
        ax.text(LANES + 0.4, 1.5, "fast", ha="left", va="center", fontsize=7, color=lm.BLUE)
        ax.text(LANES + 0.4, 3, "store", ha="left", va="center", fontsize=7, color="#666666")

# (c) probability of divergence
ax = fig.add_subplot(gs[1, :])
p = np.linspace(0, 1, 801)
for n, col, lw in [(32, lm.ACCENT, 1.9), (8, lm.GRAY, 1.1)]:
    ax.plot(p, 1 - p**n - (1 - p)**n, color=col, lw=lw)
ax.text(0.5, 1.025, "warp of 32 lanes", ha="center", va="bottom", fontsize=8,
        color=lm.ACCENT)
ax.text(0.045, 0.2, "8 lanes", ha="left", fontsize=7.5, color=lm.GRAY)
p0 = 0.1
v0 = 1 - p0**32 - (1 - p0)**32
ax.plot([p0], [v0], "o", ms=4.5, color=lm.CORAL, zorder=4)
lm.annotate(ax, f"$p=0.1$: {v0:.1%} of warps\nrun both paths", xy=(p0, v0),
            xytext=(0.3, 0.5), color=lm.CORAL)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.12)
ax.set_xlabel("probability $p$ that one lane takes the slow path")
ax.set_ylabel("P(warp runs both paths)", fontsize=8)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("(c) how often a warp diverges", loc="left", fontsize=8.3, pad=3)
lm.save(fig, __file__, "ch01_divergence")
print("mixed warp: lanes taking slow path =", int(take_mixed.sum()))
