"""Chapter 6, figure ch06_langevin: gradient ascent vs Langevin dynamics on the
three-bump density of ch06_score (exact score).

(a) gradient ascent on log p from 12 starts: every path stops on a peak.
(b) one Langevin chain (step eta = 0.005) for 600 steps: it keeps wandering.
(c)-(e) 3,000 independent Langevin chains from a uniform start, after
    0, 600 and 10,000 steps, with the fraction of chains in each bump
    (targets 0.5, 0.3, 0.2).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture, clean_axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
M2 = Mixture([0.5, 0.3, 0.2], [[-1.1, -0.6], [1.2, -0.4], [0.1, 1.25]],
             [0.32 ** 2, 0.4 ** 2, 0.3 ** 2])
LIM = 2.4
g = np.linspace(-LIM, LIM, 240)
GX, GY = np.meshgrid(g, g)
P = np.exp(M2.logpdf(np.stack([GX.ravel(), GY.ravel()], 1))).reshape(GX.shape)
ETA = 0.005


def backdrop(ax):
    ax.contour(GX, GY, P, levels=np.linspace(0.05, P.max(), 6), colors=[lm.ACCENT],
               linewidths=0.45, alpha=0.45)
    clean_axes(ax, LIM)


fig, axs = plt.subplots(1, 5, figsize=(lm.WIDTHS["wide"], 1.6), gridspec_kw=dict(wspace=0.05))

# (a) gradient ascent
rng = np.random.default_rng(4)
starts = rng.uniform(-2.1, 2.1, (12, 2))
ax = axs[0]
backdrop(ax)
for x in starts:
    path = [x.copy()]
    for _ in range(400):
        x = x + ETA * M2.score(x[None])[0]
        path.append(x.copy())
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color=lm.GRAY, lw=0.8)
    ax.plot(*path[0], "o", ms=2.2, color=lm.GRAY)
    ax.plot(*path[-1], "o", ms=3.2, color=lm.CORAL)
ax.set_title("(a) no noise", fontsize=8.5, pad=3)

# (b) one Langevin chain
ax = axs[1]
backdrop(ax)
x = np.array([1.8, 1.9])
path = [x.copy()]
r = np.random.default_rng(11)
for _ in range(600):
    x = x + ETA * M2.score(x[None])[0] + np.sqrt(2 * ETA) * r.standard_normal(2)
    path.append(x.copy())
path = np.array(path)
ax.plot(path[:, 0], path[:, 1], color=lm.CORAL, lw=0.5, alpha=0.85)
ax.plot(*path[0], "o", ms=3, color=lm.INK)
ax.set_title("(b) one chain", fontsize=8.5, pad=3)

# (c)-(e) many chains
r = np.random.default_rng(5)
X = r.uniform(-LIM, LIM, (3000, 2))
snaps = {0: X.copy()}
for k in range(1, 10001):
    X = X + ETA * M2.score(X) + np.sqrt(2 * ETA) * r.standard_normal(X.shape)
    if k in (600, 10000):
        snaps[k] = X.copy()
for ax, k, lab in zip(axs[2:], [0, 600, 10000], ["(c)", "(d)", "(e)"]):
    backdrop(ax)
    Y = snaps[k]
    ax.scatter(Y[:, 0], Y[:, 1], s=0.6, lw=0, color=lm.CORAL, alpha=0.55)
    ax.set_title(f"{lab} {k:,} steps", fontsize=8.5, pad=3)

# bump fractions (assign each chain to its nearest bump, in units of its width)
for ax, k in zip(axs[3:], [600, 10000]):
    Y = snaps[k]
    d = ((Y[:, None, :] - M2.m[None]) ** 2).sum(-1) / M2.v[None]
    fr = np.bincount(np.argmin(d, 1), minlength=3) / len(Y)
    print(f"bump fractions after {k} steps:", fr, "(target", M2.pi, ")")
    for j in range(3):
        off = {0: (-0.05, -0.72), 1: (0.05, -0.8), 2: (0.7, 0.3)}[j]
        ax.text(M2.m[j, 0] + off[0], M2.m[j, 1] + off[1], f"{fr[j]:.2f}", fontsize=7.5,
                ha="center", va="center", color=lm.INK,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
lm.save(fig, __file__, "ch06_langevin")
