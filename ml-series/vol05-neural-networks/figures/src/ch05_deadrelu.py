"""Chapter 5: dying ReLUs.
(a) a healthy ReLU unit h = max(0, w.x + b) on a 2-D data cloud: it is
    active (shaded) on part of the data, so some examples send it gradient;
(b) after one oversized update pushes b far negative, the active half-plane
    misses every data point: h = 0 and h' = 0 for all examples, forever;
(c) measured: fraction of hidden ReLU units that output 0 on every training
    point after 300 steps of full-batch gradient descent (3 hidden layers of
    64 units, He init, two-spirals toy data), for several learning rates.
    Dots: 8 random seeds; line: median. Runs that diverged are omitted."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

warnings.filterwarnings("ignore")
lm.setup(accent="283593")

# ---------------- (c) the experiment ----------------
def spirals(N=400, seed=0, noise=0.15):
    rng = np.random.default_rng(seed)
    n = N // 2; t = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
    x1 = np.c_[t * np.cos(t), t * np.sin(t)] / (3 * np.pi) * 2
    X = np.r_[x1, -x1] + noise * rng.standard_normal((2 * n, 2)) / 3
    return X, np.r_[np.zeros(n), np.ones(n)]

def dead_fraction(lr, seed, depth=3, width=64, steps=300):
    X, y = spirals()
    rng = np.random.default_rng(seed)
    sizes = [2] + [width] * depth + [1]
    Ws = [rng.standard_normal((sizes[i + 1], sizes[i])) * np.sqrt(2 / sizes[i]) for i in range(depth + 1)]
    bs = [np.zeros(sizes[i + 1]) for i in range(depth + 1)]
    for _ in range(steps):
        hs, As = [X], []
        for l in range(depth + 1):
            a = hs[-1] @ Ws[l].T + bs[l]; As.append(a)
            hs.append(np.maximum(a, 0) if l < depth else a)
        z = As[-1][:, 0]
        if not np.all(np.isfinite(z)): return np.nan
        d = ((1 / (1 + np.exp(-z)) - y) / len(y))[:, None]
        for l in range(depth, -1, -1):
            gW, gb = d.T @ hs[l], d.sum(0)
            if l > 0: d = (d @ Ws[l]) * (As[l - 1] > 0)
            Ws[l] -= lr * gW; bs[l] -= lr * gb
    hs = X; dead = []
    for l in range(depth):
        a = hs @ Ws[l].T + bs[l]; dead.append(np.mean(np.all(a <= 0, axis=0))); hs = np.maximum(a, 0)
    return np.mean(dead) if np.all(np.isfinite(hs)) else np.nan

lrs = [0.01, 0.03, 0.1, 0.3, 1.0, 1.5]
res = np.array([[dead_fraction(lr, s) for s in range(8)] for lr in lrs])
print(np.round(res, 2))

# ---------------- (a), (b) the geometry ----------------
rng = np.random.default_rng(1)
P = rng.standard_normal((120, 2)) * [0.9, 0.7]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
g = np.linspace(-3, 3, 300); G1, G2 = np.meshgrid(g, g)
w = np.array([1.0, 0.6])
for k, (b, lab) in enumerate([(0.3, "(a) a healthy unit"), (-3.6, "(b) after a huge step on $b$")]):
    ax = fig.add_axes([0.02 + 0.3 * k, 0.08, 0.26, 0.78])
    act = (w[0] * G1 + w[1] * G2 + b) > 0
    ax.contourf(G1, G2, act, levels=[0.5, 1.5], colors=[lm.ACCENT], alpha=0.13)
    xs = np.linspace(-3, 3, 10); ax.plot(xs, -(w[0] * xs + b) / w[1], color=lm.ACCENT, lw=1.2)
    on = P @ w + b > 0
    ax.scatter(*P[on].T, s=7, color=lm.ACCENT, zorder=3, lw=0)
    ax.scatter(*P[~on].T, s=7, color=lm.GRAY, alpha=0.6, zorder=3, lw=0)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
    fig.text(0.02 + 0.3 * k, 0.98, lab, fontsize=8.5, va="top")
    if k == 0:
        ax.text(2.85, 2.6, "active:\n$h>0$", fontsize=7.5, color=lm.ACCENT, ha="right", va="top")
        ax.text(-2.85, -2.75, "$h=0$", fontsize=7.5, color=lm.GRAY)
        ax.text(2.85, -2.1, f"{on.sum()} points\nsend gradient", fontsize=7.5, ha="right", va="bottom")
    else:
        lm.annotate(ax, "active,\nbut empty", xy=(2.55, 2.4), xytext=(1.3, -1.9), color=lm.ACCENT)
        ax.text(-2.85, 2.6, "0 points send\ngradient: stuck", fontsize=7.5, va="top", color=lm.WARN)

ax = fig.add_axes([0.70, 0.2, 0.29, 0.62])
for i, lr in enumerate(lrs):
    v = res[i][np.isfinite(res[i])]
    ax.scatter(np.full(len(v), lr) * np.exp(rng.uniform(-0.08, 0.08, len(v))), v, s=8,
               color=lm.CORAL, alpha=0.55, lw=0)
med = [np.median(r[np.isfinite(r)]) for r in res]
ax.plot(lrs, med, color=lm.CORAL, lw=1.5)
ax.set_xscale("log"); ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
ax.set_xlabel(r"learning rate $\eta$", labelpad=1)
fig.text(0.70, 0.98, "(c) dead units after training", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_deadrelu")
