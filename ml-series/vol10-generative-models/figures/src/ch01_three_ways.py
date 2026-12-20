"""Chapter 1: three ways to turn noise into a sample (Figure ch01_three_ways).

Target: a crescent-shaped mixture of 7 round Gaussians (sd 0.2, equal
weights) whose centres lie on an arc of radius 2.  Everything is computed
exactly from this mixture (no training).
(a) noise: z ~ N(0, I_2), with a grid of z-coordinates.
(b) one leap: the triangular ("Knothe-Rosenblatt") map
      x1 = F1^{-1}(Phi(z1)),  x2 = F_{2|1}^{-1}(Phi(z2) | x1)
    sends N(0, I) exactly to the target; the grid of (a) is drawn warped.
(c) one coordinate at a time: draw x1 from the marginal p(x1) (bottom), then
    x2 from the conditional p(x2 | x1) (slices at three values of x1).
(d) many small steps: noise of standard deviation sigma is added to the
    target (sigma up to 3); the probability-flow ODE dx/dsigma =
    -sigma * grad log p_sigma(x) (exact score of the noised mixture) carries
    40 noisy points back to the data as sigma shrinks to 0.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="C2185B")
ang = np.deg2rad(np.linspace(200, 340, 7))
MU = 2.0 * np.c_[np.cos(ang), np.sin(ang)] + np.array([0, 1.3])
S = 0.2; K = len(MU); PI = np.ones(K) / K
NOISE = LinearSegmentedColormap.from_list("nz", ["#C9CCD2", lm.PURPLE, lm.ACCENT])


def sample_target(n, rng):
    k = rng.integers(K, size=n)
    return MU[k] + S * rng.standard_normal((n, 2))


g1 = np.linspace(-4, 4, 4001)
F1 = (PI[None] * norm.cdf((g1[:, None] - MU[None, :, 0]) / S)).sum(1)
g2 = np.linspace(-3, 4, 4001)


def F1inv(u):
    return np.interp(u, F1, g1)


def cond_w(x1):
    w = PI * norm.pdf((x1 - MU[:, 0]) / S)
    return w / w.sum()


def F2inv(u, x1):
    w = cond_w(x1)
    F = (w[None] * norm.cdf((g2[:, None] - MU[None, :, 1]) / S)).sum(1)
    return np.interp(u, F, g2)


def T(z):
    z = np.atleast_2d(z)
    x1 = F1inv(norm.cdf(z[:, 0]))
    x2 = np.array([F2inv(norm.cdf(b), a) for a, b in zip(x1, z[:, 1])])
    return np.c_[x1, x2]


def score(x, sig):
    v = S ** 2 + sig ** 2
    d = x[:, None, :] - MU[None]
    lw = -(d ** 2).sum(-1) / (2 * v)
    w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    return -(w[:, :, None] * d).sum(1) / v


def frame(ax, title, lim=(-2.9, 2.9, -2.0, 1.9)):
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=8.5, loc="left", pad=3)


rng = np.random.default_rng(4)
fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.95), gridspec_kw=dict(wspace=0.07))
levels = [-1.2, 0, 1.2]
tt = np.linspace(-2.6, 2.6, 160)
cols = [lm.BLUE, lm.GOLD, lm.GREEN]

# (a) noise
ax = axs[0]; frame(ax, "(a) noise $\\mathbf{z}$")
Z = rng.standard_normal((350, 2))
ax.scatter(Z[:, 0], Z[:, 1], s=2.5, color="#9a9ea6", lw=0)
for l in [-1.8, -1.2, -0.6, 0, 0.6, 1.2, 1.8]:
    ax.plot(np.full_like(tt, l), tt, color="#c4c4c4", lw=0.5)
for c, l in zip(cols, levels):
    ax.plot(tt, np.full_like(tt, l), color=c, lw=1.1)

# (b) one leap
ax = axs[1]; frame(ax, "(b) one leap")
X = T(Z)
for l in [-1.8, -1.2, -0.6, 0, 0.6, 1.2, 1.8]:
    V = T(np.c_[np.full_like(tt, l), tt]); ax.plot(V[:, 0], V[:, 1], color="#c4c4c4", lw=0.5)
for c, l in zip(cols, levels):
    H = T(np.c_[tt, np.full_like(tt, l)]); ax.plot(H[:, 0], H[:, 1], color=c, lw=1.1, zorder=5)
ax.scatter(X[:, 0], X[:, 1], s=2.5, color=lm.ACCENT, lw=0, zorder=4, alpha=0.8)

# (c) one coordinate at a time
ax = axs[2]; frame(ax, "(c) piece by piece")
xx = np.linspace(-2.9, 2.9, 600)
p1 = (PI[None] * norm.pdf((xx[:, None] - MU[None, :, 0]) / S) / S).sum(1)
base = -1.85
ax.fill_between(xx, base, base + 0.55 * p1 / p1.max(), color=lm.GRAY, alpha=0.35, lw=0)
ax.text(-2.75, base + 0.08, "$p(x_1)$", fontsize=7.5, color="#555555")
yy = np.linspace(-1.3, 1.9, 500)
for x1 in [-1.55, 0.0, 1.0]:
    w = cond_w(x1)
    p2 = (w[None] * norm.pdf((yy[:, None] - MU[None, :, 1]) / S) / S).sum(1)
    ax.plot([x1, x1], [base, 1.9], color="#cccccc", lw=0.5, ls="--")
    ax.fill_betweenx(yy, x1, x1 + 0.5 * p2 / p2.max(), color=lm.ACCENT, alpha=0.45, lw=0)
    ax.plot(x1, base, "o", ms=2.5, color=lm.INK)
ax.text(-0.2, 1.35, "$p(x_2 \\mid x_1)$", fontsize=7.5, color=lm.ACCENT)
Xs = sample_target(250, rng)
ax.scatter(Xs[:, 0], Xs[:, 1], s=2.0, color="#777777", lw=0, alpha=0.5)

# (d) many small steps
ax = axs[3]; frame(ax, "(d) many small steps", (-6.0, 6.0, -4.14, 4.0))
BG = sample_target(300, np.random.default_rng(9)); ax.scatter(BG[:, 0], BG[:, 1], s=1.5, color="#bbbbbb", lw=0)
smax = 3.0
x0 = sample_target(40, rng) + smax * rng.standard_normal((40, 2))
sig = np.geomspace(smax, 1e-3, 600)
traj = [x0.copy()]; x = x0.copy()
for a, b in zip(sig[:-1], sig[1:]):
    # Heun step for dx/dsigma = -sigma * score
    f1 = -a * score(x, a)
    xe = x + (b - a) * f1
    f2 = -b * score(xe, b)
    x = x + (b - a) * 0.5 * (f1 + f2)
    traj.append(x.copy())
traj = np.array(traj)
for i in range(traj.shape[1]):
    P = traj[:, i]
    for j in range(0, len(P) - 1, 6):
        ax.plot(P[j:j + 7, 0], P[j:j + 7, 1], color=NOISE(j / len(P)), lw=0.7)
ax.scatter(traj[0, :, 0], traj[0, :, 1], s=4, color="#9a9ea6", lw=0, zorder=4)
ax.scatter(traj[-1, :, 0], traj[-1, :, 1], s=5, color=lm.ACCENT, lw=0, zorder=5)
print("final spread to nearest centre:", np.min(np.linalg.norm(traj[-1][:, None] - MU[None], axis=-1), 1).max())
lm.save(fig, __file__, "ch01_three_ways")
