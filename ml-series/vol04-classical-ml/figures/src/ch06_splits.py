"""Chapter 6: choosing a split.
  ch06_impurity    (a) Gini, entropy/2 and misclassification rate for a
                   two-class node with class-1 fraction p; (b) the chord
                   picture: a node with p = 0.2 split into two equal halves
                   with p = 0.04 and p = 0.36. The weighted child impurity is
                   the midpoint of the chord; misclassification is linear on
                   [0, 1/2], so its chord lies on the curve and the gain is 0.
  ch06_split_scan  the ten-applicant example: impurity decrease (Gini) for
                   every candidate threshold on each feature.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")

p = np.linspace(0, 1, 401)
gini = 2 * p * (1 - p)
with np.errstate(divide="ignore", invalid="ignore"):
    ent = -(np.where(p > 0, p * np.log2(p), 0) + np.where(p < 1, (1 - p) * np.log2(1 - p), 0))
mis = np.minimum(p, 1 - p)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45))
a1.plot(p, gini, color=lm.ACCENT)
a1.plot(p, ent / 2, color=lm.PURPLE)
a1.plot(p, mis, color=lm.GRAY)
a1.text(0.5, 0.515, "entropy ÷ 2", color=lm.PURPLE, ha="center", va="bottom", fontsize=8.5)
a1.text(0.64, 0.40, "Gini", color=lm.ACCENT, ha="center", va="center", fontsize=8.5)
a1.text(0.5, 0.2, "misclassification", color=lm.GRAY, ha="center", va="center", fontsize=8.5)
a1.set_xlabel("fraction of class 1 in the node, $p$")
a1.set_ylabel("impurity")
a1.set_ylim(0, 0.6)
a1.set_xticks([0, 0.5, 1])
a1.set_yticks([0, 0.25, 0.5])
a1.set_title("(a) three ways to score a node", fontsize=9)

pp, pl, pr = 0.2, 0.04, 0.36
g = lambda q: 2 * q * (1 - q)
m = lambda q: min(q, 1 - q)
a2.plot(p, gini, color=lm.ACCENT)
a2.plot(p, mis, color=lm.GRAY)
for f, col in [(g, lm.ACCENT), (m, lm.GRAY)]:
    a2.plot([pl, pr], [f(pl), f(pr)], color=col, lw=1.0, ls=(0, (3, 2)))
    a2.plot([pl, pr], [f(pl), f(pr)], "o", color=col, ms=4.5, mec="white", mew=0.6)
    a2.plot([pp], [f(pp)], "o", color=col, ms=5.5, mfc="white", mew=1.4)
    a2.plot([pp], [(f(pl) + f(pr)) / 2], "s", color=col, ms=4.5)
# gap annotations
gc = (g(pl) + g(pr)) / 2
a2.annotate("", xy=(pp, gc), xytext=(pp, g(pp)),
            arrowprops=dict(arrowstyle="<->", color=lm.ACCENT, lw=0.9, shrinkA=3, shrinkB=3))
a2.text(pp - 0.03, (gc + g(pp)) / 2 + 0.006, "gain 0.05", color=lm.ACCENT, fontsize=7.5,
        ha="right", va="center")
lm.annotate(a2, "misclassification gain 0:\nchord lies on the line", (pp + 0.005, m(pp) - 0.005),
            (0.43, 0.06), color=lm.GRAY)
a2.text(pl, g(pl) + 0.03, "left\nchild", ha="center", va="bottom", fontsize=7.5, linespacing=0.95)
a2.text(pr, g(pr) + 0.04, "right child", ha="center", va="bottom", fontsize=7.5)
lm.annotate(a2, "parent", (pp - 0.006, g(pp) + 0.008), (0.06, 0.43))
a2.set_xlim(0, 0.6)
a2.set_ylim(0, 0.6)
a2.set_xticks([0, pl, pp, pr, 0.5])
a2.set_xticklabels(["0", ".04", ".2", ".36", ".5"])
a2.set_yticks([0, 0.25, 0.5])
a2.set_xlabel("$p$")
a2.set_title("(b) children average along a chord", fontsize=9)
fig.subplots_adjust(wspace=0.28)
lm.save(fig, __file__, "ch06_impurity")

# ---------------------------------------------------------------- split scan
names = "ABCDEFGHIJ"
D = np.array([(25, 40, 1), (30, 15, 1), (38, 45, 1), (45, 10, 0), (52, 35, 1),
              (60, 20, 0), (66, 25, 0), (70, 50, 1), (90, 30, 0), (105, 15, 0)], float)
X, y = D[:, :2], D[:, 2]


def gini_node(v):
    if len(v) == 0:
        return 0.0
    q = v.mean()
    return 2 * q * (1 - q)


fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.2), sharey=True)
for f, ax in enumerate(axes):
    xs = np.unique(X[:, f])
    ts, gains = [], []
    for a, b in zip(xs[:-1], xs[1:]):
        t = (a + b) / 2
        mk = X[:, f] <= t
        cost = (mk.sum() * gini_node(y[mk]) + (~mk).sum() * gini_node(y[~mk])) / len(y)
        ts.append(t)
        gains.append(0.5 - cost)
    ts, gains = np.array(ts), np.array(gains)
    print("feature", f, list(zip(ts, np.round(gains, 4))))
    k = int(np.argmax(gains))
    best_overall = (f == 1)
    for t, gval in zip(ts, gains):
        col = lm.ACCENT if (t == ts[k]) else lm.GRAY
        ax.plot([t, t], [0, gval], color=col, lw=2.2 if t == ts[k] else 1.4,
                solid_capstyle="butt")
        ax.plot([t], [gval], "o", color=col, ms=3.2)
    ax.text(ts[k], gains[k] + 0.03, f"{ts[k]:g}: {gains[k]:.3f}", ha="center",
            va="bottom", color=lm.ACCENT, fontsize=8)
    # the applicants as a strip below the axis
    seen = {}
    for i in range(len(y)):
        col = lm.CORAL if y[i] == 1 else lm.BLUE
        mk = "D" if y[i] == 1 else "o"
        j = seen.get(X[i, f], 0)
        seen[X[i, f]] = j + 1
        ax.plot([X[i, f]], [-0.055 - 0.05 * j], mk, color=col, ms=5, mec="white",
                mew=0.5, clip_on=False)
    for v, cnt in seen.items():
        lab = ",".join(names[i] for i in range(len(y)) if X[i, f] == v)
        ax.text(v, -0.085 - 0.05 * (cnt - 1), lab, ha="center", va="top",
                fontsize=7, color=lm.INK)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_ylim(-0.19, 0.45)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel(["income (\\$k)", "debt (% of income)"][f])
    ax.set_title(["(a) splitting on income", "(b) splitting on debt"][f], fontsize=9)
    ax.tick_params(axis="x", length=0, pad=3)
axes[0].set_ylabel("Gini decrease")
axes[0].set_xlim(18, 110)
axes[1].set_xlim(5, 58)
fig.subplots_adjust(wspace=0.1)
lm.save(fig, __file__, "ch06_split_scan")
