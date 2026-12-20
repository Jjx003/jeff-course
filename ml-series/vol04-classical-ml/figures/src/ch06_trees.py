"""Chapter 6: single trees and bagged trees on synthetic loan data.

Data (all synthetic, seeded): income x1 ~ U[20, 120] (thousands of dollars),
debt ratio x2 ~ U[0, 60] (% of income). The probability of default is
    p = sigmoid(s),  s = (x2 - (12 + 0.33 x1)) / 6  (+ 2.5 if x1 < 35),
so the true 50% boundary is a slanted line with a step at income 35.
Class 1 = default (coral), class 0 = repaid (blue).

Figures:
  ch06_partition   the depth-3 tree (min 15 per leaf) drawn as boxes in the
                   plane; the matching tree diagram is TikZ in the chapter.
  ch06_depth       boundaries of trees of depth 1, 3, 6 and fully grown.
  ch06_depth_curve train and test error against depth, averaged over 50
                   training sets of 300 points.
  ch06_bagging     two fully grown trees on two bootstrap samples, bagging
                   (200 trees) and a random forest (200 trees, m = 1).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import lmstyle as lm
from ch06_treelib import Tree, bootstrap

lm.setup(accent="A93226")
NEG, POS = lm.BLUE, lm.CORAL
PROB_CMAP = LinearSegmentedColormap.from_list(
    "p", ["#B9D7E7", "#F7F7F7", "#F4BBA9"])


def credit(rng, N, sharp=6.0):
    inc = rng.uniform(20, 120, N)
    debt = rng.uniform(0, 60, N)
    s = (debt - (12 + 0.33 * inc)) / sharp
    s = np.where(inc < 35, s + 2.5, s)
    p = 1 / (1 + np.exp(-s))
    y = (rng.uniform(size=N) < p).astype(float)
    return np.c_[inc, debt], y, p


def true_boundary(ax):
    xa = np.linspace(20, 35, 50)
    xb = np.linspace(35, 120, 50)
    kw = dict(color=lm.INK, lw=1.0, ls=(0, (3, 2)), alpha=0.75, zorder=4)
    ax.plot(xa, 12 + 0.33 * xa - 15, **kw)
    ax.plot([35, 35], [12 + 0.33 * 35 - 15, 12 + 0.33 * 35], **kw)
    ax.plot(xb, 12 + 0.33 * xb, **kw)


def scatter(ax, X, y, s=9):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=s, c=NEG, lw=0.4,
               edgecolor="white", zorder=5)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=s, c=POS, lw=0.4,
               edgecolor="white", zorder=5, marker="D")


def style(ax, xlabel=True, ylabel=True):
    ax.set_xlim(20, 120)
    ax.set_ylim(0, 60)
    ax.set_xticks([20, 60, 100])
    ax.set_yticks([0, 30, 60])
    if xlabel:
        ax.set_xlabel("income (\\$k)")
    if ylabel:
        ax.set_ylabel("debt (% of income)")


G1, G2 = np.meshgrid(np.linspace(20, 120, 400), np.linspace(0, 60, 300))
GRID = np.c_[G1.ravel(), G2.ravel()]


def prob_map(ax, prob, contour=False):
    P = prob.reshape(G1.shape)
    ax.imshow(P, extent=(20, 120, 0, 60), origin="lower", aspect="auto",
              cmap=PROB_CMAP, vmin=0, vmax=1, interpolation="nearest", zorder=0)
    if contour:
        ax.contour(G1, G2, P, levels=[0.5], colors=[lm.ACCENT], linewidths=0.8,
                   zorder=3)


X, y, _ = credit(np.random.default_rng(3), 300)
Xt, yt, pt = credit(np.random.default_rng(99), 20000)
BAYES = np.mean(np.minimum(pt, 1 - pt))
print("Bayes error", BAYES)


def err(model_pred, Xe, ye):
    return np.mean((model_pred(Xe) > 0.5) != ye)


# ------------------------------------------------------------ partition
def leaves_boxes(tree, node=0, box=(20, 120, 0, 60), out=None):
    if out is None:
        out = []
    f = tree.feature[node]
    if f < 0:
        out.append((box, tree.value[node], tree.n[node]))
        return out
    t = tree.threshold[node]
    x0, x1, y0, y1 = box
    if f == 0:
        lb, rb = (x0, t, y0, y1), (t, x1, y0, y1)
    else:
        lb, rb = (x0, x1, y0, t), (x0, x1, t, y1)
    leaves_boxes(tree, tree.left[node], lb, out)
    leaves_boxes(tree, tree.right[node], rb, out)
    return out


tree3 = Tree(max_depth=3, min_leaf=15).fit(X, y)
for i in range(len(tree3.value)):
    print(i, tree3.feature[i], round(tree3.threshold[i], 1), tree3.left[i],
          tree3.right[i], round(tree3.value[i], 3), tree3.n[i])
print("depth-3 tree test error", err(tree3.predict, Xt, yt))

fig, ax = lm.figure(2.75, aspect=0.86)
for (x0, x1, y0, y1), v, n in leaves_boxes(tree3):
    col = POS if v > 0.5 else NEG
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=col,
                           alpha=0.08 + 0.22 * abs(v - 0.5) * 2, lw=0, zorder=0))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                           edgecolor=lm.ACCENT, lw=1.1, zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{100 * v:.0f}%", ha="center",
            va="center", fontsize=8, color="black", zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
scatter(ax, X, y, s=7)
true_boundary(ax)
style(ax)
lm.save(fig, __file__, "ch06_partition")

# ------------------------------------------------------------ depth strip
fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.05), sharey=True)
for k, (ax, d) in enumerate(zip(axes, [1, 3, 6, None])):
    t = Tree(max_depth=d).fit(X, y)
    prob_map(ax, t.predict(GRID))
    scatter(ax, X, y, s=5)
    true_boundary(ax)
    style(ax, ylabel=(k == 0))
    name = "fully grown" if d is None else f"depth {d}"
    ax.set_title(f"({'abcd'[k]}) {name}, {t.n_leaves} leaves", fontsize=8.5)
    ax.text(0.97, 0.04, f"train {100 * err(t.predict, X, y):.0f}%\n"
            f"test {100 * err(t.predict, Xt, yt):.0f}%", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
fig.subplots_adjust(wspace=0.08)
lm.save(fig, __file__, "ch06_depth")

# ------------------------------------------------------------ depth curve
depths = np.arange(1, 15)
tr = np.zeros((50, len(depths)))
te = np.zeros_like(tr)
leaves = np.zeros_like(tr)
Xt2, yt2 = Xt[:5000], yt[:5000]
for s in range(50):
    Xs, ys, _ = credit(np.random.default_rng(1000 + s), 300)
    for j, d in enumerate(depths):
        t = Tree(max_depth=d).fit(Xs, ys)
        tr[s, j] = err(t.predict, Xs, ys)
        te[s, j] = err(t.predict, Xt2, yt2)
        leaves[s, j] = t.n_leaves
print("depth curve test:", np.round(te.mean(0), 3))
print("leaves:", np.round(leaves.mean(0), 1))
fig, ax = lm.figure("text", aspect=0.5)
ax.axhline(100 * BAYES, color=lm.GRAY, lw=1, ls=(0, (3, 2)))
ax.text(14, 100 * BAYES - 1.3, "best possible (Bayes) error", ha="right",
        va="top", color=lm.GRAY, fontsize=8)
ax.plot(depths, 100 * tr.mean(0), color=lm.BLUE, marker="o", ms=3)
ax.plot(depths, 100 * te.mean(0), color=lm.CORAL, marker="o", ms=3)
ax.text(10.5, 100 * tr.mean(0)[9] + 1.5, "training error", color=lm.BLUE,
        fontsize=8.5)
ax.text(10.5, 100 * te.mean(0)[9] + 1.2, "test error", color=lm.CORAL,
        fontsize=8.5)
jbest = int(np.argmin(te.mean(0)))
lm.annotate(ax, "sweet spot", (depths[jbest], 100 * te.mean(0)[jbest]),
            (depths[jbest] + 1.6, 100 * te.mean(0)[jbest] + 5.5), color=lm.ACCENT)
ax.set_xlabel("maximum depth")
ax.set_ylabel("error (%)")
ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14])
ax.set_ylim(0, 25)
ax.set_xlim(0.5, 14.5)
lm.save(fig, __file__, "ch06_depth_curve")

# ------------------------------------------------------------ bagging strip
rng = np.random.default_rng(11)
B = 200
probs_bag = np.zeros(len(GRID))
probs_rf = np.zeros(len(GRID))
test_bag = np.zeros(len(Xt))
test_rf = np.zeros(len(Xt))
singles = []
for b in range(B):
    idx = bootstrap(rng, len(y))
    tb = Tree().fit(X, y, idx)
    tf = Tree(max_features=1, rng=rng).fit(X, y, idx)
    probs_bag += tb.predict(GRID) / B
    probs_rf += tf.predict(GRID) / B
    test_bag += tb.predict(Xt) / B
    test_rf += tf.predict(Xt) / B
    if b < 2:
        singles.append((tb, idx))

fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.05), sharey=True)
for k in range(2):
    tb, idx = singles[k]
    ax = axes[k]
    prob_map(ax, tb.predict(GRID))
    u = np.unique(idx)
    scatter(ax, X[u], y[u], s=5)
    ax.set_title(f"({'ab'[k]}) one tree, sample {k + 1}", fontsize=8.5)
    e = err(tb.predict, Xt, yt)
    ax.text(0.97, 0.04, f"test {100 * e:.0f}%", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
for k, (pg, ptst, name) in enumerate([(probs_bag, test_bag, "(c) bagging, 200 trees"),
                                      (probs_rf, test_rf, "(d) random forest, 200")]):
    ax = axes[2 + k]
    prob_map(ax, pg)
    scatter(ax, X, y, s=5)
    ax.set_title(name, fontsize=8.5)
    e = np.mean((ptst > 0.5) != yt)
    print(name, "test error", e)
    ax.text(0.97, 0.04, f"test {100 * e:.0f}%", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
for k, ax in enumerate(axes):
    true_boundary(ax)
    style(ax, ylabel=(k == 0))
fig.subplots_adjust(wspace=0.08)
lm.save(fig, __file__, "ch06_bagging")
