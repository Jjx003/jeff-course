"""Chapter 4: (1) margin figure — how many paths of each length an unrolled
residual network with 54 blocks has (binomial counts), with the band of path
lengths that Veit, Wilber & Belongie (2016) found carries most of the gradient
in ResNet-110 (5-17 blocks).  (2) EfficientNet compound scaling with the
paper's coefficients alpha=1.2, beta=1.1, gamma=1.15: growth of depth, width,
resolution and cost with phi, and how each doubling of cost is shared out."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from math import comb, log2
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

# ---------------------------------------------------------------- (1) path lengths
n = 54
k = np.arange(n + 1)
cnt = np.array([comb(n, i) for i in k], dtype=float)
frac = cnt / cnt.sum()
fig, ax = lm.figure("margin", aspect=1.0)
ax.axvspan(4.5, 17.5, color=lm.ACCENT, alpha=0.13, lw=0)
ax.bar(k, cnt, width=0.85, color=["#B8743A" if 5 <= i <= 17 else "#CDB49C" for i in k], bottom=0.6)
ax.set_yscale("log"); ax.set_ylim(0.6, 1e18)
ax.set_yticks([1, 1e5, 1e10, 1e15]); ax.set_yticklabels(["1", "$10^5$", "$10^{10}$", "$10^{15}$"])
ax.set_xlim(-1, 55); ax.set_xticks([0, 27, 54])
ax.set_xlabel("path length (blocks)", fontsize=7.5)
ax.set_ylabel("number of paths", fontsize=7.5)
ax.tick_params(labelsize=7)
ax.text(11, 3e16, "most\ngradient", fontsize=7, color=lm.ACCENT, ha="center", va="center")
print("fraction of paths with 5..17 blocks: %.2e" % frac[5:18].sum())
print("fraction with 20..34: %.3f" % frac[20:35].sum())
lm.save(fig, __file__, "ch04_paths")

# ---------------------------------------------------------------- (2) compound scaling
a, b, g = 1.2, 1.1, 1.15
phi = np.linspace(0, 7, 200)
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.1),
                         gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.95))
ax = axes[0]
curves = [("cost", (a * b * b * g * g) ** phi, lm.ACCENT, 2.0),
          ("depth", a ** phi, lm.BLUE, 1.4),
          ("resolution", g ** phi, lm.GREEN, 1.4),
          ("width", b ** phi, lm.PURPLE, 1.4)]
for name, y, c, lw in curves:
    ax.plot(phi, y, color=c, lw=lw)
    ax.text(7.15, y[-1], name, color=c, fontsize=7.2, va="center")
ax.set_yscale("log", base=2)
ax.set_yticks([1, 2, 4, 8, 16, 32, 64, 128]); ax.set_yticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
ax.set_xlim(0, 7); ax.set_xticks(range(8))
ax.set_xlabel("compound coefficient $\\phi$"); ax.set_ylabel("multiple of B0")
ax.set_title("(a) everything grows together", loc="left", fontsize=8.5)

ax = axes[1]
parts = [("depth", log2(a), lm.BLUE), ("width", 2 * log2(b), lm.PURPLE), ("resolution", 2 * log2(g), lm.GREEN)]
tot = sum(p[1] for p in parts); bottom = 0
for name, v, c in parts:
    ax.bar([0], [v / tot * 100], bottom=bottom, color=c, width=0.9)
    ax.text(0, bottom + v / tot * 50, f"{name}\n{100 * v / tot:.0f}%", ha="center", va="center",
            color="white", fontsize=7.2)
    bottom += v / tot * 100
    print(name, "share %.1f%%" % (100 * v / tot))
ax.set_xlim(-0.5, 0.5); ax.set_xticks([]); ax.set_ylim(0, 100)
ax.spines["bottom"].set_visible(False)
ax.set_ylabel("share of the extra cost (%)", fontsize=8)
ax.set_title("(b) one step of $\\phi$", loc="left", fontsize=8.5)
print("alpha beta^2 gamma^2 =", a * b * b * g * g, " at phi=7:", (a*b*b*g*g)**7, "res", 224 * g**7)
lm.save(fig, __file__, "ch04_scaling")
