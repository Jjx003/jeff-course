"""Ch 8 opening figure: the Apple-and-Treasure map; 20 seeds of supervised
imitation vs 20 seeds of REINFORCE with identical policy, lr and batch size."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.patches as mpatches
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")
d = lab.cached("hook", lab.exp_hook)


def smooth(x, k=10):
    x = np.asarray(x, float)
    c = np.convolve(x, np.ones(k) / k, mode="valid")
    return np.concatenate([np.full(k - 1, np.nan), c])


fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[0.92, 1, 1], wspace=0.38)

# (a) the map
ax = fig.add_subplot(gs[0])
for r in range(5):
    for c in range(5):
        ax.add_patch(mpatches.Rectangle((c, 4 - r), 1, 1, fc="#FBF8F1", ec="#D9D2C3", lw=0.8))
def cell(r, c, color, txt, sub):
    ax.add_patch(mpatches.Rectangle((c, 4 - r), 1, 1, fc=color, ec="#D9D2C3", lw=0.8, alpha=0.9))
    ax.text(c + 0.5, 4 - r + 0.58, txt, ha="center", va="center", fontsize=9, weight="bold", color="white")
    ax.text(c + 0.5, 4 - r + 0.25, sub, ha="center", va="center", fontsize=7, color="white")
cell(0, 0, lm.GRAY, "S", "start")
cell(2, 0, lm.GREEN, "A", "+0.25")
cell(4, 4, lm.ACCENT, "T", "+1")
# shortest paths
ax.annotate("", xy=(0.5, 2.62), xytext=(0.5, 4.3), arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=1.3))
xs = [0.5, 1.5, 1.5, 1.5, 1.5, 4.25]
ys = [4.5, 4.5, 3.5, 2.5, 0.5, 0.5]
ax.plot([0.62, 1.5, 1.5], [4.38, 4.38, 0.5], color=lm.ACCENT, lw=1.1, ls=(0, (3, 2)))
ax.annotate("", xy=(4.15, 0.5), xytext=(1.5, 0.5), arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.1, ls=(0, (3, 2))))
ax.text(2.5, -0.42, "apple: 2 steps; treasure: 8", ha="center", fontsize=7.5, color=lm.INK)
ax.set_xlim(-0.05, 5.05); ax.set_ylim(-0.6, 5.05); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) Apple and Treasure", fontsize=8.5, loc="left")

it = np.arange(300)
# (b) imitation
ax = fig.add_subplot(gs[1])
for r in d["imitation"]:
    ax.plot(it, smooth(r), color=lm.GRAY, lw=0.8, alpha=0.6)
ax.set_title("(b) supervised: imitate an expert", fontsize=8.5, loc="left")
ax.set_xlabel("update"); ax.set_ylabel("return per episode")
ax.set_ylim(0, 1.05)
# (c) RL
ax2 = fig.add_subplot(gs[2], sharey=ax)
for r in d["rl"]:
    fin = np.mean(r[-30:])
    col = lm.ACCENT if fin > 0.6 else (lm.CORAL if fin < 0.35 else lm.PURPLE)
    ax2.plot(it, smooth(r), color=col, lw=0.8, alpha=0.75)
ax2.set_title("(c) RL: collect your own data", fontsize=8.5, loc="left")
ax2.set_xlabel("update")
n_ok = sum(np.mean(r[-30:]) > 0.6 for r in d["rl"])
ax2.text(8, 0.78, f"{n_ok} of 20\nseeds find\nthe treasure", ha="left", va="top", fontsize=7.5, color=lm.ACCENT)
ax2.text(298, 0.08, "the rest settle for the apple", ha="right", va="center", fontsize=7.5, color=lm.CORAL)
lm.save(fig, __file__, "ch08_hook")
