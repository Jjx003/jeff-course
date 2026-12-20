"""Chapter 7: batch norm makes the loss blind to the length of the weights.
One unit z = BN(w . x) (gamma = 1, beta = 0) feeding a logistic output with
fixed slope 3, on a synthetic two-class problem in the plane (200 points).
(a) Loss contours over the weight plane: they are rays, so every gradient is
perpendicular to w. Two gradient-descent runs (eta = 0.12, 10 steps) point the
same way at the start but have different lengths. (b) Minibatch SGD (batch 20,
eta = 0.5) for 3000 steps, with and without weight decay: without it the
weight length creeps upwards; with it, it settles where the decay balances
the outward push."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(0)
n = 100
X = np.r_[rng.normal([1.0, 0.4], 0.7, (n, 2)), rng.normal([-0.6, -0.8], 0.7, (n, 2))]
y = np.r_[np.ones(n), np.zeros(n)]
S, EPS = 3.0, 1e-8


def loss_grad(w, Xb, yb):
    a = Xb @ w
    mu, var = a.mean(), a.var()
    inv = 1 / np.sqrt(var + EPS)
    z = (a - mu) * inv
    s = S * z
    L = np.mean(np.logaddexp(0, s) - yb * s)
    dz = S * (1 / (1 + np.exp(-s)) - yb) / len(yb)
    da = inv * (dz - dz.mean() - z * (dz * z).mean())   # BN backward
    return L, Xb.T @ da


# check scale invariance and orthogonality numerically
w0 = np.array([0.3, -1.1])
L1, g1 = loss_grad(w0, X, y); L2, g2 = loss_grad(3 * w0, X, y)
print("L(w), L(3w):", L1, L2, " |g(w)|/|g(3w)|:", np.linalg.norm(g1) / np.linalg.norm(g2),
      " w.g:", w0 @ g1)

fig, (ax, bx) = lm.figure("wide", aspect=0.42, ncols=2, gridspec_kw=dict(width_ratios=[1, 1.15]))
R = 2.6
g = np.linspace(-R, R, 241)
W1, W2 = np.meshgrid(g, g)
Lgrid = np.vectorize(lambda a, b: loss_grad(np.array([a, b]), X, y)[0] if a * a + b * b > 1e-4 else np.nan)(W1, W2)
cf = ax.contourf(W1, W2, Lgrid, levels=14, cmap=lm.cmap(), alpha=0.55)
ax.contour(W1, W2, Lgrid, levels=14, colors=lm.ACCENT, linewidths=0.35, alpha=0.5)
for r in (0.5, 1.0, 1.5, 2.0, 2.5):
    ax.add_patch(__import__("matplotlib").patches.Circle((0, 0), r, fill=False, lw=0.4,
                                                          ls=(0, (2, 2)), color="#999999"))
best = None
for start_len, col, lab in ((0.8, lm.CORAL, "short $\\mathbf{w}$: big turns"),
                             (2.0, lm.GOLD, "long $\\mathbf{w}$: small turns")):
    d = np.array([-0.75, 0.66]); w = start_len * d / np.linalg.norm(d)
    P = [w.copy()]
    for _ in range(10):
        _, gr = loss_grad(w, X, y)
        w = w - 0.12 * gr
        P.append(w.copy())
    P = np.array(P)
    ax.plot(P[:, 0], P[:, 1], "-o", color=col, ms=2.5, lw=1.2, zorder=5)
    ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    print(lab, "norms", np.round(np.linalg.norm(P, axis=1)[[0, 1, 4, 10]], 3),
          "angle", np.round(ang[[0, 1, 4, 10]], 1))
# gradient arrows on a circle (perpendicular to w)
for th in np.radians([215, 265, 315, 10]):
    w = 1.5 * np.array([np.cos(th), np.sin(th)])
    _, gr = loss_grad(w, X, y)
    v = -gr / np.linalg.norm(gr) * 0.45
    ax.annotate("", xy=w + v, xytext=w, arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9))
    ax.plot(*w, "o", color=lm.INK, ms=2)
ax.plot(0, 0, "+", color=lm.INK, ms=6)
ax.set_aspect("equal"); ax.set_xlim(-R, R); ax.set_ylim(-R, R)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
ax.set_title("(a) loss is constant along every ray", loc="left")
box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
ax.text(0.55, 1.05, "short start:\nbig turns", color=lm.CORAL, fontsize=7.5, bbox=box)
ax.text(-2.45, 2.3, "long start: small turns", color=lm.WARN, fontsize=7.5, bbox=box)
ax.text(1.0, -2.35, "arrows: $-\\nabla\\mathcal{L}$, always\nat right angles to $\\mathbf{w}$",
        color=lm.INK, fontsize=7, bbox=box)

# (b) SGD with and without weight decay
for wd, col, lab in ((0.0, lm.GRAY, "no weight decay"), (0.01, lm.ACCENT, r"weight decay $\lambda=0.01$")):
    r2 = np.random.default_rng(1)
    w = np.array([0.3, -0.5]); norms = []
    for t in range(3000):
        idx = r2.choice(2 * n, 20, replace=False)
        _, gr = loss_grad(w, X[idx], y[idx])
        w = w - 0.5 * (gr + wd * w)
        norms.append(np.linalg.norm(w))
    norms = np.array(norms)
    bx.plot(np.arange(1, 3001), norms, color=col, lw=1.5)
    print(lab, "norm at 100/1000/3000:", np.round(norms[[99, 999, 2999]], 3))
    bx.text(2950, norms[-1] + 0.08, lab, color=col, fontsize=8, ha="right")
bx.set_xlabel("SGD step"); bx.set_ylabel(r"weight length $\|\mathbf{w}\|$")
bx.set_title("(b) the length drifts, unless it is decayed", loc="left")
bx.set_xlim(0, 3000); bx.set_ylim(0, 2.35)
fig.tight_layout(w_pad=2.0)
lm.save(fig, __file__, "ch07_scaleinv")
