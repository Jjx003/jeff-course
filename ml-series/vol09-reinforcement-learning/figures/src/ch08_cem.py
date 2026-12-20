"""Ch08: planning by optimisation with the cross-entropy method (CEM).

A point mass in the plane (position x, velocity v, dt = 0.1) must get from
(0, 0) to the goal (4, 0) around a round obstacle, within H = 30 steps.
An action is an acceleration in [-1, 1]^2. CEM samples 150 action sequences
from independent Gaussians, simulates each with the model, keeps the 15
cheapest (the elites), and refits the Gaussians to them. Seed 0.

ch08_cem : four CEM iterations, small multiples
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from matplotlib.patches import Circle
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
H, N, NE, ITERS, DT = 30, 150, 15, 6, 0.1
SHOW = [0, 1, 3, 5]
GOAL = np.array([4.0, 0.0])
OBS, RAD = np.array([2.0, 0.1]), 0.75


def rollout(A):
    """A: (n, H, 2) accelerations -> positions (n, H+1, 2)."""
    A = np.clip(A, -1, 1)
    n = len(A)
    x, v = np.zeros((n, 2)), np.zeros((n, 2))
    xs = [x]
    for t in range(H):
        v = v + DT * 3.0 * A[:, t]
        x = x + DT * v
        xs.append(x)
    return np.stack(xs, 1), v


def cost(XV, A):
    X, v = XV
    d = np.linalg.norm(X - GOAL, axis=-1)
    inside = np.linalg.norm(X - OBS, axis=-1) < RAD
    return (0.1 * (d ** 2).sum(1) + 5 * d[:, -1] ** 2 + 50 * inside.sum(1)
            + 0.01 * (np.clip(A, -1, 1) ** 2).sum((1, 2)) + 2 * (v ** 2).sum(1))


rng = np.random.default_rng(0)
mu, sd = np.zeros((H, 2)), 0.6 * np.ones((H, 2))
snaps = []
for it in range(ITERS):
    A = mu + sd * rng.standard_normal((N, H, 2))
    XV = rollout(A)
    X = XV[0]
    c = cost(XV, A)
    el = np.argsort(c)[:NE]
    snaps.append((X, el, c))
    mu, sd = A[el].mean(0), A[el].std(0) + 1e-3
    XVm = rollout(mu[None])
    Xm = XVm[0]
    print(f"iter {it+1}: best cost {c.min():.1f}, elite mean {c[el].mean():.1f}, "
          f"median {np.median(c):.1f}, mean plan cost {cost(XVm, mu[None])[0]:.1f}, "
          f"avg action std {sd.mean():.2f}")
    snaps[-1] = snaps[-1] + (Xm[0],)

fig, axes = lm.figure("text", aspect=0.78, ncols=2, nrows=2, gridspec_kw=dict(wspace=0.05, hspace=0.16))
axes = axes.ravel()
for k, ax in zip(SHOW, axes):
    X, el, c, Xm = snaps[k]
    ax.add_patch(Circle(OBS, RAD, fc="#D5D8DC", ec="#85929E", lw=0.7, zorder=1))
    for i in range(N):
        if i not in el:
            ax.plot(X[i, :, 0], X[i, :, 1], color=lm.GRAY, lw=0.35, alpha=0.45, zorder=2)
    for i in el:
        ax.plot(X[i, :, 0], X[i, :, 1], color=ACC, lw=0.8, alpha=0.85, zorder=3)
    ax.plot(Xm[:, 0], Xm[:, 1], color=lm.CORAL, lw=1.8, zorder=4)
    ax.plot(0, 0, "o", ms=4.5, color=lm.INK, zorder=5)
    ax.plot(*GOAL, "*", ms=9, color=lm.GOLD, mec="#9A6F0E", mew=0.5, zorder=5)
    ax.set_xlim(-0.6, 4.8)
    ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#D0D3D8"); sp.set_linewidth(0.6)
    ax.set_title(f"iteration {k+1}", fontsize=8.5, pad=3)
bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
axes[0].text(0, -0.3, "start", fontsize=7.4, ha="center", va="top", zorder=7, bbox=bb)
axes[0].text(GOAL[0], -0.35, "goal", fontsize=7.4, ha="center", va="top", zorder=7, bbox=bb)
axes[0].text(OBS[0], OBS[1] + RAD + 0.12, "obstacle", fontsize=7.2, ha="center", va="bottom",
             color="#5D6D7E", zorder=7, bbox=bb)
lm.save(fig, __file__, "ch08_cem")
