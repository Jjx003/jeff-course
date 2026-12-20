"""Max-margin classifier: KKT complementary slackness picks out the support vectors."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from ch06_common import lm, label, white_halo

rng = np.random.default_rng(7)
Xp = rng.normal([1.4, 1.2], 0.55, size=(12, 2))
Xn = rng.normal([-1.0, -0.8], 0.55, size=(12, 2))
X = np.r_[Xp, Xn]; y = np.r_[np.ones(12), -np.ones(12)]
N = len(y)
# primal: minimise 1/2 ||w||^2 s.t. y_n (w.x_n + b) >= 1
cons = [{"type": "ineq", "fun": (lambda z, n=n: y[n] * (z[:2] @ X[n] + z[2]) - 1)} for n in range(N)]
res = minimize(lambda z: 0.5 * z[:2] @ z[:2], np.zeros(3), constraints=cons, method="SLSQP",
               options=dict(ftol=1e-12, maxiter=500))
w, b = res.x[:2], res.x[2]
# dual for the multipliers: maximise sum mu - 1/2 sum mu_i mu_j y_i y_j x_i.x_j
K = (y[:, None] * X) @ (y[:, None] * X).T
dres = minimize(lambda m: 0.5 * m @ K @ m - m.sum(), np.zeros(N), jac=lambda m: K @ m - 1,
                bounds=[(0, None)] * N, constraints=[{"type": "eq", "fun": lambda m: m @ y}],
                method="SLSQP", options=dict(ftol=1e-14, maxiter=1000))
mu = dres.x
mu[mu < 1e-6] = 0
print("w", w, "b", b, "margin", 2 / np.linalg.norm(w))
print("support:", np.nonzero(mu)[0], mu[mu > 0])
print("w from multipliers", (mu * y) @ X)
slack = y * (X @ w + b) - 1
print("complementary slackness max |mu*slack|", np.max(np.abs(mu * slack)))

fig, ax = lm.figure("text", aspect=0.72)
g = np.linspace(-3, 3.5, 300)
GX, GY = np.meshgrid(g, g)
F = GX * w[0] + GY * w[1] + b
ax.contourf(GX, GY, F, levels=[-100, -1, 1, 100], colors=["#EAF2F8", "#F7F5FA", "#FBEDE8"])
ax.contour(GX, GY, F, levels=[0], colors=[lm.INK], linewidths=1.4)
ax.contour(GX, GY, F, levels=[-1, 1], colors=[lm.GRAY], linewidths=0.9, linestyles="--")
ax.scatter(*Xp.T, color=lm.CORAL, s=18, zorder=5, edgecolor="white", linewidth=0.5)
ax.scatter(*Xn.T, color=lm.BLUE, s=18, zorder=5, edgecolor="white", linewidth=0.5)
for n in np.nonzero(mu)[0]:
    ax.scatter(*X[n], s=95, facecolor="none", edgecolor=lm.GOLD, linewidth=1.6, zorder=6)
    t = ax.text(X[n, 0] + 0.17, X[n, 1] - 0.05, f"$\\mu={mu[n]:.2f}$", fontsize=7.5, va="center", zorder=7)
    white_halo(t)
white_halo(ax.text(-2.65, -2.45, r"every other point: $\mu_n=0$", fontsize=7.5, ha="left"))
ax.set_xlim(-2.8, 3.3); ax.set_ylim(-2.7, 3.0)
ax.set_aspect("equal")
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
# label the lines
ang = np.degrees(np.arctan2(-w[0], w[1]))
x1 = -1.95; x2 = -(w[0] * x1 + b) / w[1]
white_halo(ax.text(x1, x2 + 0.08, "decision boundary", fontsize=7.5, rotation=ang,
                   rotation_mode="anchor", ha="left", va="bottom"))
# margin double arrow, perpendicular to the boundary
u = w / np.linalg.norm(w)
c = np.array([1.9, -(w[0] * 1.9 + b) / w[1]])
lo, hi = c - u / np.linalg.norm(w), c + u / np.linalg.norm(w)
ax.annotate("", xy=hi, xytext=lo, arrowprops=dict(arrowstyle="<|-|>", color=lm.INK, lw=0.8, shrinkA=0, shrinkB=0))
white_halo(ax.text(*(hi + np.array([0.12, 0.05])), "margin $2/\\|\\mathbf{w}\\|$", fontsize=7.5, va="bottom"))
lm.save(fig, __file__, "ch06_svm")
