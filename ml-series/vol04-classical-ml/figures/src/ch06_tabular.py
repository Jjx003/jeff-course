"""Chapter 6: what axis-aligned trees are good and bad at.
  ch06_tabular (a) a target with cliffs (a staircase plus 0.3 x, noise sd 0.15):
                   boosted stumps (150 rounds, min 3 per leaf) vs a Gaussian
                   process with an RBF
                   kernel whose lengthscale maximises the marginal likelihood
                   (Chapter 5).
               (b) labels y = [x1 > 0] (5% flipped): boosted trees find the
                   axis-aligned boundary with a few splits.
               (c) the same data rotated by 45 degrees: the boundary is now
                   diagonal, and the trees must build a staircase.
Boosting: log loss (b, c) or squared loss (a), depth-2 trees, eta = 0.1,
200 rounds. All data are synthetic (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm
from ch06_treelib import Tree

lm.setup(accent="A93226")
sig = lambda a: 1 / (1 + np.exp(-a))


def boost(X, y, Xs_list, loss="sq", M=200, eta=0.1, depth=2, min_leaf=1):
    if loss == "sq":
        F0 = y.mean()
    else:
        F0 = np.log(y.mean() / (1 - y.mean()))
    F = np.full(len(y), F0)
    outs = [np.full(len(Z), F0) for Z in Xs_list]
    for m in range(M):
        g = y - (F if loss == "sq" else sig(F))
        t = Tree(task="reg", max_depth=depth, min_leaf=min_leaf).fit(X, g)
        F += eta * t.predict(X)
        for o, Z in zip(outs, Xs_list):
            o += eta * t.predict(Z)
    return outs


# ------------------------------------------------------------ (a) cliff
rng = np.random.default_rng(8)
N = 80
x = np.sort(rng.uniform(0, 1, N))
f = lambda t: np.select([t < 0.3, t < 0.55, t < 0.8], [0.0, 1.5, 0.5], 2.0) + 0.3 * t
y = f(x) + 0.15 * rng.standard_normal(N)
grid = np.linspace(0, 1, 800)
xt = rng.uniform(0, 1, 4000)
yt = f(xt) + 0.15 * rng.standard_normal(4000)
Fg, Ft = boost(x[:, None], y, [grid[:, None], xt[:, None]], M=150, depth=1, min_leaf=3)


def kern(a, b, ell, tau):
    return tau ** 2 * np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * ell ** 2))


def gp(ell, tau, s2, xs):
    ym = y.mean()
    K = kern(x, x, ell, tau) + s2 * np.eye(N)
    L = np.linalg.cholesky(K)
    al = np.linalg.solve(L.T, np.linalg.solve(L, y - ym))
    lml = -0.5 * (y - ym) @ al - np.log(np.diag(L)).sum() - 0.5 * N * np.log(2 * np.pi)
    return ym + kern(xs, x, ell, tau) @ al, lml


best = None
for ell in np.geomspace(0.01, 1, 60):
    for tau in [0.5, 1, 2]:
        for s2 in np.geomspace(1e-3, 0.3, 25):
            _, lml = gp(ell, tau, s2, grid[:2])
            if best is None or lml > best[0]:
                best = (lml, ell, tau, s2)
_, ell, tau, s2 = best
print("GP hyperparameters", ell, tau, s2)
Gg, _ = gp(ell, tau, s2, grid)
Gt, _ = gp(ell, tau, s2, xt)
mse_b = np.mean((yt - Ft) ** 2)
mse_g = np.mean((yt - Gt) ** 2)
print("test MSE boosting", mse_b, "GP", mse_g, "noise", 0.15 ** 2)

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.15),
                         gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
a = axes[0]
a.scatter(x, y, s=6, color=lm.INK, alpha=0.5, lw=0)
a.plot(grid, Gg, color=lm.BLUE, lw=1.4)
a.plot(grid, Fg, color=lm.ACCENT, lw=1.4)
a.text(0.99, 0.3, f"stumps: test MSE {mse_b:.3f}", color=lm.ACCENT,
       fontsize=7.5, va="top", ha="right")
a.text(0.99, 0.03, f"GP: test MSE {mse_g:.3f}", color=lm.BLUE,
       fontsize=7.5, va="top", ha="right")
a.set_xlabel("$x$")
a.set_ylabel("$y$")
a.set_ylim(-0.4, 2.6)
a.set_xticks([0, 0.5, 1])
a.set_title("(a) cliffs in the target", fontsize=8.5)

# ------------------------------------------------------------ (b), (c) axes
rng = np.random.default_rng(3)
N = 200
U = rng.uniform(-1, 1, (N, 2))
lab = (U[:, 0] > 0).astype(float)
flip = rng.uniform(size=N) < 0.05
lab[flip] = 1 - lab[flip]
Ut = rng.uniform(-1, 1, (4000, 2))
labt = (Ut[:, 0] > 0).astype(float)
c45 = np.sqrt(0.5)
R = np.array([[c45, -c45], [c45, c45]])
g1, g2 = np.meshgrid(np.linspace(-1.45, 1.45, 300), np.linspace(-1.45, 1.45, 300))
GG = np.c_[g1.ravel(), g2.ravel()]
cm = LinearSegmentedColormap.from_list("p", ["#B9D7E7", "#F7F7F7", "#F4BBA9"])
for k, (ax, rot) in enumerate(zip(axes[1:], [False, True])):
    Xb = U @ R.T if rot else U
    Xbt = Ut @ R.T if rot else Ut
    Pg, Pt = boost(Xb, lab, [GG, Xbt], loss="log")
    errt = np.mean((Pt > 0) != labt)
    print("rotated" if rot else "axis", "test error", errt)
    inside = (np.abs((GG @ R) if rot else GG) <= 1).all(1)
    img = np.where(inside, sig(Pg), np.nan).reshape(g1.shape)
    ax.imshow(img, extent=(-1.45, 1.45, -1.45, 1.45), origin="lower", cmap=cm,
              vmin=0, vmax=1, interpolation="nearest")
    ax.scatter(Xb[lab == 0, 0], Xb[lab == 0, 1], s=5, c=lm.BLUE, lw=0.3, edgecolor="white")
    ax.scatter(Xb[lab == 1, 0], Xb[lab == 1, 1], s=5, c=lm.CORAL, lw=0.3,
               edgecolor="white", marker="D")
    if rot:
        ax.plot([-1.0, 1.0], [1.0, -1.0], color=lm.INK, lw=0.9, ls=(0, (3, 2)))
    else:
        ax.plot([0, 0], [-1, 1], color=lm.INK, lw=0.9, ls=(0, (3, 2)))
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(["(b) boundary along an axis", "(c) the same, rotated 45°"][k],
                 fontsize=8.5)
    ax.text(0.5, -0.02, f"test error {100 * errt:.1f}%", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.5)
fig.subplots_adjust(wspace=0.12)
lm.save(fig, __file__, "ch06_tabular")
