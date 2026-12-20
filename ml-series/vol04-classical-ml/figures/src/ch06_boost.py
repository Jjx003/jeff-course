"""Chapter 6: gradient boosting.
  ch06_boost_steps   least-squares boosting with stumps (eta = 0.5) on noisy
                     1D data. Top: the ensemble F_m after m rounds. Bottom:
                     the residuals y - F_{m-1} that tree m was fit to, and
                     tree m itself.
  ch06_functional_gd log-loss boosting on 1D two-class data: (a) the negative
                     gradient y_n - p_n at each training point; (b) a depth-2
                     tree fit to those numbers is a function defined
                     everywhere; (c) the probability after 1, 10 and 40 rounds.
  ch06_shrinkage     test and training error against rounds for four learning
                     rates (depth-2 trees, averaged over 3 training sets of 300) on Friedman's (1991) synthetic
                     regression benchmark #1 with D = 10 inputs.
All data are synthetic (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_treelib import Tree

lm.setup(accent="A93226")

# ------------------------------------------------------------ boosting steps
rng = np.random.default_rng(4)
N = 60
x = np.sort(rng.uniform(0, 1, N))
f_true = lambda t: np.sin(2 * np.pi * t) + 1.2 * (t > 0.62)
y = f_true(x) + 0.25 * rng.standard_normal(N)
X = x[:, None]
grid = np.linspace(0, 1, 600)
G = grid[:, None]
eta = 0.5
F = np.full(N, y.mean())
Fg = np.full(len(grid), y.mean())
snap = {}
for m in range(1, 101):
    r = y - F
    t = Tree(task="reg", max_depth=1).fit(X, r)
    snap[m] = dict(r=r.copy(), h=t.predict(G), F_before=Fg.copy())
    F = F + eta * t.predict(X)
    Fg = Fg + eta * t.predict(G)
    snap[m]["F"] = Fg.copy()
    snap[m]["mse"] = np.mean((y - F) ** 2)
show = [1, 2, 5, 50]
fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 3.1), sharex=True,
                         gridspec_kw=dict(height_ratios=[1.25, 1]))
for k, m in enumerate(show):
    a, b = axes[0, k], axes[1, k]
    a.plot(grid, f_true(grid), color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
    a.scatter(x, y, s=6, color=lm.INK, alpha=0.55, lw=0)
    a.plot(grid, snap[m]["F"], color=lm.ACCENT, lw=1.6)
    a.set_title(f"after {m} tree{'s' if m > 1 else ''}", fontsize=8.5)
    a.text(0.03, 0.04, f"train MSE {snap[m]['mse']:.2f}", transform=a.transAxes,
           fontsize=7.5, color=lm.ACCENT)
    a.set_ylim(-1.6, 2.6)
    b.axhline(0, color="#BBBBBB", lw=0.6)
    b.vlines(x, 0, snap[m]["r"], color=lm.BLUE, lw=0.7, alpha=0.8)
    b.scatter(x, snap[m]["r"], s=5, color=lm.BLUE, lw=0)
    b.plot(grid, snap[m]["h"], color=lm.CORAL, lw=1.5)
    b.set_ylim(-1.8, 1.8)
    if k:
        a.set_yticklabels([])
        b.set_yticklabels([])
    b.set_xticks([0, 0.5, 1])
    b.set_xlabel("$x$")
axes[0, 0].set_ylabel("ensemble $F_m$")
axes[1, 0].set_ylabel("residuals")
axes[1, 0].text(0.04, 0.95, f"tree {show[0]}", color=lm.CORAL, fontsize=7.5,
                transform=axes[1, 0].transAxes, va="top")
for k, m in enumerate(show[1:], 1):
    axes[1, k].text(0.04, 0.95, f"tree {m}", color=lm.CORAL, fontsize=7.5,
                    transform=axes[1, k].transAxes, va="top")
fig.subplots_adjust(wspace=0.08, hspace=0.12)
lm.save(fig, __file__, "ch06_boost_steps")
print("boost steps MSE:", {m: round(snap[m]["mse"], 3) for m in [1, 2, 5, 50, 100]})

# ------------------------------------------------------------ functional GD
rng = np.random.default_rng(2)
N = 40
x = np.sort(rng.uniform(0, 1, N))
p_true = lambda t: 0.08 + 0.84 * np.exp(-((t - 0.55) / 0.17) ** 2)
y = (rng.uniform(size=N) < p_true(x)).astype(float)
X = x[:, None]
sig = lambda a: 1 / (1 + np.exp(-a))
F0 = np.log(y.mean() / (1 - y.mean()))
F = np.full(N, F0)
Fg = np.full(len(grid), F0)
hist = {0: sig(Fg).copy()}
first_tree = None
ETA_C = 0.3
for m in range(1, 41):
    r = y - sig(F)
    t = Tree(task="reg", max_depth=2, min_leaf=5).fit(X, r)
    if m == 1:
        first_tree = (r.copy(), t.predict(G))
    F = F + ETA_C * t.predict(X)
    Fg = Fg + ETA_C * t.predict(G)
    hist[m] = sig(Fg).copy()
fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.15))
a = axes[0]
p0 = sig(F0)
a.axhline(p0, color=lm.GRAY, lw=1.0)
a.text(0.5, p0 + 0.035, f"current $p_n = {p0:.2f}$", color=lm.INK, fontsize=7.5,
       ha="center", va="bottom", zorder=6,
       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
for xi, yi in zip(x, y):
    col = lm.CORAL if yi == 1 else lm.BLUE
    a.annotate("", xy=(xi, yi), xytext=(xi, p0),
               arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7,
                               mutation_scale=6, shrinkA=0, shrinkB=0))
a.scatter(x, y, s=8, c=[lm.CORAL if v else lm.BLUE for v in y], zorder=5, lw=0)
a.set_ylim(-0.08, 1.08)
a.set_yticks([0, 0.5, 1])
a.set_ylabel("label / probability")
a.set_title("(a) the arrows $y_n - p_n$", fontsize=8.5)
b = axes[1]
r1, h1 = first_tree
b.axhline(0, color="#BBBBBB", lw=0.6)
b.scatter(x, r1, s=8, c=[lm.CORAL if v else lm.BLUE for v in y], lw=0, zorder=5)
b.plot(grid, h1, color=lm.ACCENT, lw=1.6)
b.text(0.98, -0.6, "defined for every $x$", color=lm.ACCENT, fontsize=7.5, ha="right")
b.set_ylim(-0.75, 0.75)
b.set_ylabel("$y_n - p_n$")
b.set_title("(b) a tree fit to the arrows", fontsize=8.5)
c = axes[2]
c.plot(grid, p_true(grid), color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
for m, col in [(1, lm.GOLD), (10, lm.PURPLE), (40, lm.ACCENT)]:
    c.plot(grid, hist[m], color=col, lw=1.4)
    print("round", m, "train log loss", -np.mean(y * np.log(np.interp(x, grid, hist[m])) + (1 - y) * np.log(1 - np.interp(x, grid, hist[m]))))
c.text(0.98, 0.425, "$m = 1$", color=lm.GOLD, fontsize=7.5, ha="right")
c.text(0.98, 0.225, "10", color=lm.PURPLE, fontsize=7.5, ha="right")
c.text(0.6, 0.86, "40", color=lm.ACCENT, fontsize=7.5, ha="left")
lm.annotate(c, "truth", (0.415, 0.53), (0.08, 0.68), color=lm.GRAY)
c.scatter(x, y, s=8, c=[lm.CORAL if v else lm.BLUE for v in y], lw=0, zorder=5)
c.set_ylim(-0.08, 1.08)
c.set_yticks([0, 0.5, 1])
c.set_title("(c) probability after $m$ rounds", fontsize=8.5)
for ax in axes:
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("$x$")
fig.subplots_adjust(wspace=0.38)
lm.save(fig, __file__, "ch06_functional_gd")


# ------------------------------------------------------------ shrinkage
def friedman1(rng, N, sd=1.0):
    X = rng.uniform(size=(N, 10))
    f = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
         + 10 * X[:, 3] + 5 * X[:, 4])
    return X, f + sd * rng.standard_normal(N), f


Xt, yt, ft = friedman1(np.random.default_rng(1), 3000)
M = 2000
SETS = 3
etas = [1.0, 0.3, 0.1, 0.03]
cols = [lm.GOLD, lm.GREEN, lm.BLUE, lm.ACCENT]
curves = {eta: [np.zeros(M), np.zeros(M)] for eta in etas}
for s in range(SETS):
    X, y, _ = friedman1(np.random.default_rng(10 + s), 300)
    for eta in etas:
        F = np.full(len(y), y.mean())
        Ft = np.full(len(yt), y.mean())
        for m in range(M):
            t = Tree(task="reg", max_depth=2).fit(X, y - F)
            F += eta * t.predict(X)
            Ft += eta * t.predict(Xt)
            curves[eta][0][m] += np.mean((y - F) ** 2) / SETS
            curves[eta][1][m] += np.mean((yt - Ft) ** 2) / SETS
for eta in etas:
    tr, te = curves[eta]
    j = int(np.argmin(te))
    print(f"eta {eta}: best test MSE {te[j]:.3f} at round {j + 1}; final {te[-1]:.3f}; train final {tr[-1]:.4f}")
fig, ax = lm.figure("text", aspect=0.56)
ms = np.arange(1, M + 1)
for eta, col in zip(etas, cols):
    tr, te = curves[eta]
    ax.plot(ms, te, color=col, lw=1.5)
    ax.plot(ms, tr, color=col, lw=0.8, ls=(0, (2, 2)), alpha=0.9)
    j = int(np.argmin(te))
    ax.plot([ms[j]], [te[j]], "o", color=col, ms=4.5, mec="white", mew=0.7, zorder=5)
ax.axhline(1.0, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(1.15, 1.07, "noise variance (best possible test error)", color=lm.GRAY,
        fontsize=7.5, va="bottom")
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=c_, lw=1.5) for c_ in cols]
hs.append(Line2D([], [], color=lm.INK, lw=0.8, ls=(0, (2, 2))))
ax.legend(hs, [f"$\\eta = {e:g}$" for e in etas] + ["training error"],
          loc="lower left", fontsize=7.5, handlelength=1.8, labelspacing=0.3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, M)
ax.set_ylim(0.05, 30)
ax.set_yticks([0.1, 0.3, 1, 3, 10, 30])
ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1", "10", "100", "1000"])
ax.set_xlabel("number of trees $M$")
ax.set_ylabel("mean squared error")
lm.save(fig, __file__, "ch06_shrinkage")
