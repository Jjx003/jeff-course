"""Chapter 1: the perceptron learning rule, step by step, on a small 2-D
dataset (synthetic: two seeded Gaussian blobs).  Each panel shows the boundary
after one update; the point that triggered the update is ringed."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
SEED = 0
rng = np.random.default_rng(SEED)
n = 12
Xp = rng.normal([1.6, 1.2], 0.75, (n, 2))
Xn = rng.normal([-1.0, -0.9], 0.75, (n, 2))
X = np.vstack([Xp, Xn]); y = np.r_[np.ones(n), -np.ones(n)]
Xb = np.c_[np.ones(len(X)), X]

w = np.zeros(3); states = [(w.copy(), None)]
for ep in range(200):
    m = 0
    for i in rng.permutation(len(X)):
        if y[i] * (w @ Xb[i]) <= 0:
            w = w + y[i] * Xb[i]; m += 1
            states.append((w.copy(), i))
    if m == 0:
        break
K = len(states) - 1
print("updates:", K, "epochs:", ep + 1, "final w:", w)

LIM = (-2.4, 3.0)


def mistakes(w):
    return int(np.sum(y * (Xb @ w) <= 0))


def draw_line(ax, w, **kw):
    b, w1, w2 = w
    g = np.linspace(*LIM, 50)
    if abs(w2) > 1e-9:
        ax.plot(g, -(b + w1 * g) / w2, **kw)
    elif abs(w1) > 1e-9:
        ax.axvline(-b / w1, **kw)


show = [1, 2, 3, 5, 8, K]
fig, axes = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 4.15))
g = np.linspace(*LIM, 300); XX, YY = np.meshgrid(g, g)
for ax, k in zip(axes.flat, show):
    wk, i = states[k]
    wprev, _ = states[k - 1]
    Z = wk[0] + wk[1] * XX + wk[2] * YY
    ax.contourf(XX, YY, Z, levels=[0, 1e9], colors=[lm.ACCENT], alpha=0.08)
    ax.contourf(XX, YY, Z, levels=[-1e9, 0], colors=[lm.CORAL], alpha=0.05)
    if np.any(wprev[1:] != 0):
        draw_line(ax, wprev, color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
    draw_line(ax, wk, color=lm.INK, lw=1.4)
    wrong = y * (Xb @ wk) <= 0
    ax.scatter(*Xp.T, s=30, color=lm.ACCENT, edgecolor="white", lw=0.5, zorder=4)
    ax.scatter(*Xn.T, s=24, marker="s", facecolor="white", edgecolor=lm.CORAL, lw=1.1, zorder=4)
    ax.scatter(*X[wrong].T, s=70, marker="x", color=lm.WARN, lw=0.9, zorder=5, alpha=0.8)
    ax.scatter(*X[i], s=190, facecolor="none", edgecolor=lm.GOLD, lw=1.8, zorder=6)
    ax.set_xlim(*LIM); ax.set_ylim(*LIM); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("left", "bottom", "top", "right"):
        ax.spines[s].set_visible(True); ax.spines[s].set_color("#bbbbbb")
    lab = f"after update {k} (final)" if k == K else f"after update {k}"
    ax.set_title(f"({'abcdef'[show.index(k)]}) {lab}", loc="left", fontsize=8.5)
    mk = mistakes(wk)
    ax.text(0.04, 0.96, f"{mk} wrong", transform=ax.transAxes, ha="left", va="top",
            fontsize=8, color=lm.WARN if mk else lm.GREEN,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
fig.subplots_adjust(wspace=0.08, hspace=0.22)
lm.save(fig, __file__, "ch01_training")
