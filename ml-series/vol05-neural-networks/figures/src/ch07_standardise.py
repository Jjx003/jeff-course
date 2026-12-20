"""Chapter 7: why standardising inputs helps gradient descent.
Least-squares regression on two synthetic features with standard deviations
1 and 4 (correlation 0.3), no bias. Left: loss contours in the raw weight
coordinates with 25 steps of gradient descent at the best fixed learning
rate. Right: the same after standardising each feature."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(3)
N = 400
C = np.array([[1.0, 0.3], [0.3, 1.0]])
Z = rng.multivariate_normal([0, 0], C, N)
X = Z * np.array([1.0, 4.0])
w_true = np.array([1.5, 0.4])
y = X @ w_true + rng.normal(0, 0.5, N)


def panel(ax, X, title, lim):
    H = X.T @ X / N                         # Hessian of (1/2N)||y - Xw||^2
    w_star = np.linalg.solve(H, X.T @ y / N)
    lam = np.linalg.eigvalsh(H)
    lr = 2 / (lam[0] + lam[-1])             # optimal fixed step for a quadratic
    w = w_star + np.array([-1.0, 1.0]) * lim * 0.8
    path = [w.copy()]
    for _ in range(25):
        w = w - lr * (H @ (w - w_star))
        path.append(w.copy())
    path = np.array(path)
    g = np.linspace(-lim, lim, 300)
    W1, W2 = np.meshgrid(w_star[0] + g, w_star[1] + g)
    D = np.stack([W1 - w_star[0], W2 - w_star[1]], -1)
    Lq = 0.5 * np.einsum("...i,ij,...j->...", D, H, D)
    levels = np.quantile(Lq, [0.002, 0.01, 0.03, 0.07, 0.13, 0.22, 0.34, 0.5])
    ax.contourf(W1, W2, Lq, levels=np.r_[0, levels, Lq.max()], cmap=lm.cmap(), alpha=0.32)
    ax.contour(W1, W2, Lq, levels=levels, colors=lm.ACCENT, linewidths=0.5, alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], "-o", color=lm.CORAL, ms=2.4, lw=1.1, zorder=5)
    ax.plot(*w_star, marker="*", color=lm.INK, ms=9, zorder=6)
    ax.set_aspect("equal")
    ax.set_xlim(w_star[0] - lim, w_star[0] + lim)
    ax.set_ylim(w_star[1] - lim, w_star[1] + lim)
    ax.set_title(title, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    kappa = lam[-1] / lam[0]
    err = np.linalg.norm(path - w_star, axis=1)
    print(title, "star", np.round(w_star, 3), "eigs", np.round(lam, 3), "kappa", round(kappa, 1), "lr", round(lr, 4),
          "dist after 5/10/25", np.round(err[[5, 10, 25]] / err[0], 4))
    return kappa


fig, axes = lm.figure("text", aspect=0.5, ncols=2)
k1 = panel(axes[0], X, "(a) raw features", 1.6)
mu, sd = X.mean(0), X.std(0)
Xs = (X - mu) / sd
k2 = panel(axes[1], Xs, "(b) standardised features", 1.6 * 2.2)
axes[0].set_xlabel("$w_1$  (feature with std 1)"); axes[0].set_ylabel("$w_2$  (std 4)")
axes[1].set_xlabel("$w_1$  (rescaled)"); axes[1].set_ylabel("$w_2$  (rescaled)")
axes[0].text(0.03, 0.04, rf"condition number $\approx{k1:.0f}$", transform=axes[0].transAxes,
             fontsize=7.5, color=lm.INK)
axes[1].text(0.03, 0.04, rf"condition number $\approx{k2:.1f}$", transform=axes[1].transAxes,
             fontsize=7.5, color=lm.INK)
lm.annotate(axes[0], "25 steps: still\nzig-zagging", xy=(1.62, 0.46), xytext=(1.9, 1.25), color=lm.CORAL)
lm.annotate(axes[1], "converged in\na few steps", xy=(1.35, 1.8), xytext=(2.0, 3.9), color=lm.CORAL)
fig.tight_layout(w_pad=1.2)
lm.save(fig, __file__, "ch07_standardise")
