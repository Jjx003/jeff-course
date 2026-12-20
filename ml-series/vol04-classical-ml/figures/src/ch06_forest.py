"""Chapter 6: why averaging works, and random forests.
  ch06_correlation  variance of an average of B equally correlated variables
                    (variance sigma^2 = 1, pairwise correlation rho):
                    rho + (1 - rho) / B.  Lines: the formula. Dots: a Monte
                    Carlo check (40,000 draws each).
  ch06_forest_curve test error against the number of trees for bagging and a
                    random forest (m = 4 of D = 20 features), averaged over
                    5 synthetic training sets of N = 400; the random forest's
                    out-of-bag estimate; and the average single deep tree.
Data (synthetic): x ~ N(0, I_20); P(y = 1 | x) = sigmoid(2 s) with
s = 1.2 x1 + 0.5 (x2 + ... + x11); features 12..20 are pure noise.
The script also prints the tree-to-tree correlation rho for both methods,
estimated across 80 independent training sets (quoted in the text).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_treelib import Tree, bootstrap

lm.setup(accent="A93226")

# ------------------------------------------------------------ correlation
rng = np.random.default_rng(0)
Bs = np.unique(np.round(np.logspace(0, 2, 60)).astype(int))
Bdots = np.array([1, 2, 4, 8, 16, 32, 64])
fig, ax = lm.figure("text", aspect=0.52)
cols = [lm.GRAY, lm.GREEN, lm.BLUE, lm.CORAL]
for rho, col in zip([0.0, 0.25, 0.5, 0.75], cols):
    ax.plot(Bs, rho + (1 - rho) / Bs, color=col)
    sims = []
    for B in Bdots:
        Z0 = rng.standard_normal(40000)
        Zb = rng.standard_normal((40000, B))
        avg = (np.sqrt(rho) * Z0[:, None] + np.sqrt(1 - rho) * Zb).mean(1)
        sims.append(avg.var())
    ax.plot(Bdots, sims, "o", color=col, ms=3.5, mec="white", mew=0.5)
    if rho > 0:
        ax.axhline(rho, color=col, lw=0.6, ls=(0, (2, 2)), alpha=0.8)
    ax.text(105, rho + (1 - rho) / 100, f"$\\rho = {rho:g}$", color=col,
            va="center", fontsize=8.5)
lm.annotate(ax, "the floor $\\rho\\sigma^2$: averaging cannot\nremove the error the models share",
            (30, 0.505), (6.5, 0.9), color=lm.BLUE)
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax.set_xlim(0.9, 140)
ax.set_ylim(0, 1.05)
ax.set_xlabel("number of models averaged, $B$")
ax.set_ylabel("variance of the average")
lm.save(fig, __file__, "ch06_correlation")


# ------------------------------------------------------------ forest curve
def data(rng, N, D=20):
    X = rng.standard_normal((N, D))
    s = 1.2 * X[:, 0] + 0.5 * X[:, 1:11].sum(1)
    p = 1 / (1 + np.exp(-2 * s))
    y = (rng.uniform(size=N) < p).astype(float)
    return X, y, p


Xt, yt, pt = data(np.random.default_rng(1), 4000)
BAYES = np.mean(np.minimum(pt, 1 - pt))
B = 250
S = 5
err_bag = np.zeros((S, B))
err_rf = np.zeros((S, B))
err_oob = np.full((S, B), np.nan)
err_single = np.zeros(S)
for s in range(S):
    X, y, _ = data(np.random.default_rng(10 + s), 400)
    N = len(y)
    rng = np.random.default_rng(100 + s)
    Pb = np.zeros(len(Xt))
    Pf = np.zeros(len(Xt))
    oob_sum = np.zeros(N)
    oob_cnt = np.zeros(N)
    for b in range(B):
        idx = bootstrap(rng, N)
        tb = Tree().fit(X, y, idx)
        tf = Tree(max_features=4, rng=rng).fit(X, y, idx)
        if b == 0:
            err_single[s] = np.mean((tb.predict(Xt) > 0.5) != yt)
        Pb += tb.predict(Xt)
        Pf += tf.predict(Xt)
        err_bag[s, b] = np.mean((Pb / (b + 1) > 0.5) != yt)
        err_rf[s, b] = np.mean((Pf / (b + 1) > 0.5) != yt)
        out = np.setdiff1d(np.arange(N), idx)
        oob_sum[out] += tf.predict(X[out])
        oob_cnt[out] += 1
        have = oob_cnt > 0
        if have.mean() > 0.95:
            err_oob[s, b] = np.mean((oob_sum[have] / oob_cnt[have] > 0.5) != y[have])
print("Bayes", BAYES)
print("single tree", err_single.mean())
print("bagging final", err_bag[:, -1].mean(), "rf final", err_rf[:, -1].mean(),
      "oob final", err_oob[:, -1].mean())

# tree-to-tree correlation across training sets (fixed test points)
Xc = Xt[:600]
preds = {None: [], 4: []}
for s in range(80):
    X, y, _ = data(np.random.default_rng(5000 + s), 400)
    rng = np.random.default_rng(9000 + s)
    for m in preds:
        pair = [Tree(max_features=m, rng=rng).fit(X, y, bootstrap(rng, 400)).predict(Xc)
                for _ in range(2)]
        preds[m].append(pair)
for m, v in preds.items():
    v = np.array(v)          # (sets, 2, points)
    a, b2 = v[:, 0, :], v[:, 1, :]
    cov = ((a - a.mean(0)) * (b2 - b2.mean(0))).mean(0)
    var = 0.5 * (a.var(0) + b2.var(0))
    ok = var > 1e-9
    print("max_features", m, "rho (avg over x)", np.round(np.mean(cov[ok] / var[ok]), 3),
          "rho (ratio of averages)", np.round(cov.mean() / var.mean(), 3))

fig, ax = lm.figure("text", aspect=0.55)
bs = np.arange(1, B + 1)
ax.axhline(100 * err_single.mean(), color=lm.GRAY, lw=1.2)
ax.text(B, 100 * err_single.mean() + 0.6, "one deep tree", color=lm.GRAY,
        ha="right", va="bottom", fontsize=8.5)
ax.axhline(100 * BAYES, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
ax.text(B, 100 * BAYES + 0.5, "Bayes error", color=lm.GRAY, ha="right",
        va="bottom", fontsize=8)
ax.plot(bs, 100 * err_bag.mean(0), color=lm.BLUE, lw=1.5)
ax.plot(bs, 100 * err_rf.mean(0), color=lm.ACCENT, lw=1.5)
ax.plot(bs, 100 * np.nanmean(err_oob, 0), color=lm.ACCENT, lw=1.1,
        ls=(0, (4, 2)))
ax.text(150, 100 * err_bag.mean(0)[149] + 0.6, "bagging", color=lm.BLUE,
        fontsize=8.5, va="bottom")
ax.text(150, 100 * err_rf.mean(0)[149] - 0.6, "random forest", color=lm.ACCENT,
        fontsize=8.5, va="top")
k = 60
lm.annotate(ax, "random forest,\nout-of-bag estimate", (k, 100 * np.nanmean(err_oob, 0)[k - 1]),
            (75, 30), color=lm.ACCENT)
ax.set_xlabel("number of trees")
ax.set_ylabel("test error (%)")
ax.set_xlim(0, B)
ax.set_ylim(10, 36)
lm.save(fig, __file__, "ch06_forest_curve")
