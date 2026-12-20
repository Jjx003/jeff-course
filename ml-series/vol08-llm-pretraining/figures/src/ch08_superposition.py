"""Chapter 8: a toy model of superposition (after Elhage et al., 2022).
n = 5 features, m = 2 hidden dimensions.  Each feature is 0 with probability
1 - p and Uniform(0, 1) otherwise; feature i has importance 0.8**i.
Model: h = W x,  x' = ReLU(W^T h + b),  loss = sum_i I_i (x_i - x'_i)^2.
Trained in NumPy with Adam (best of 3 seeds) for four feature densities p.
Top row: the columns of W (where each feature lives in the 2-D hidden space).
Bottom row: W^T W, which says how much writing feature j disturbs feature i."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from matplotlib.colors import to_rgb

lm.setup(accent="4A235A")
A = lm.ACCENT


def train_tms(n, m, p, imp, steps=6000, B=1024, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1 / np.sqrt(m), (m, n)); b = np.zeros(n)
    P = [W, b]; M = [np.zeros_like(q) for q in P]; S = [np.zeros_like(q) for q in P]
    for t in range(1, steps + 1):
        x = (rng.random((B, n)) < p) * rng.random((B, n))
        h = x @ W.T; y = h @ W + b; xp = np.maximum(y, 0)
        dy = 2 * imp * (xp - x) / B * (y > 0)
        g = [h.T @ dy + (dy @ W.T).T @ x, dy.sum(0)]
        for q, gg, mm, vv in zip(P, g, M, S):
            mm *= 0.9; mm += 0.1 * gg; vv *= 0.999; vv += 0.001 * gg * gg
            q -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    x = (rng.random((20000, n)) < p) * rng.random((20000, n))
    loss = (imp * (np.maximum(x @ W.T @ W + b, 0) - x) ** 2).sum(1).mean()
    return W, b, loss


n, m = 5, 2
imp = 0.8 ** np.arange(n)
dens = [1.0, 0.3, 0.1, 0.03]
res = []
for p in dens:
    W, b, l = min((train_tms(n, m, p, imp, seed=s) for s in range(3)), key=lambda r: r[2])
    res.append((W, b))
    print(p, "norms", np.linalg.norm(W, axis=0).round(2), "b", b.round(2))

base = np.array(to_rgb(A)); white = np.ones(3)
cols = [tuple(base * (1 - f) + white * f) for f in np.linspace(0, 0.62, n)]
fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 3.45),
                         gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.22, wspace=0.25))
for k, (p, (W, b)) in enumerate(zip(dens, res)):
    ax = axes[0, k]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#ddd", lw=0.6))
    for i in range(n):
        w = W[:, i]
        if np.linalg.norm(w) < 0.1:
            continue
        ax.annotate("", xy=w, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=cols[i], lw=1.6, shrinkA=0, shrinkB=0))
        ax.text(*(w * 1.22), str(i + 1), color=cols[i], fontsize=7.5, ha="center", va="center")
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.5, 1.35); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    shown = int((np.linalg.norm(W, axis=0) > 0.1).sum())
    ax.set_title(f"density $p={p:g}$", fontsize=8.5)
    ax.text(0, -1.78, f"{shown} of 5 features stored", ha="center", fontsize=7.5, color="#555")
    ax = axes[1, k]
    G = W.T @ W
    ax.imshow(G, cmap=lm.cmap("diverging"), vmin=-1.3, vmax=1.3, interpolation="nearest")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(range(1, n + 1), fontsize=6.5); ax.set_yticklabels(range(1, n + 1), fontsize=6.5)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
axes[1, 0].set_ylabel("$\\mathbf{W}^{\\top}\\mathbf{W}$", fontsize=8.5)
lm.save(fig, __file__, "ch08_superposition")
