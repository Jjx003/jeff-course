"""Chapter 1: the perceptron convergence theorem.
(a) the quantities in the theorem: radius R and margin gamma (2-D, boundary
through the origin).  (b) mistakes actually made vs the bound (R/gamma)^2 on
many synthetic separable datasets of different dimensions (seeded).
gamma is the exact best margin, found by solving the hard-margin SVM QP."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(7)


def make(D, N, m):
    u = rng.normal(size=D); u /= np.linalg.norm(u)
    X = []
    while len(X) < N:
        x = rng.normal(size=D); x *= rng.uniform() ** (1 / D) / np.linalg.norm(x)
        if abs(x @ u) >= m:
            X.append(x)
    X = np.array(X); y = np.sign(X @ u)
    return X, y


def best_margin(X, y):
    A = y[:, None] * X
    cons = {"type": "ineq", "fun": lambda v: A @ v - 1, "jac": lambda v: A}
    v0 = np.linalg.lstsq(A, np.ones(len(y)), rcond=None)[0]
    v0 = v0 / max(np.min(A @ v0), 1e-6) if np.min(A @ v0) > 0 else v0
    r = minimize(lambda v: v @ v, v0, jac=lambda v: 2 * v, constraints=[cons],
                 method="SLSQP", options=dict(maxiter=500, ftol=1e-12))
    v = r.x
    return np.min(A @ v) / np.linalg.norm(v), v / np.linalg.norm(v)


def perceptron(X, y):
    w = np.zeros(X.shape[1]); k = 0
    while True:
        m = 0
        for i in rng.permutation(len(X)):
            if y[i] * (w @ X[i]) <= 0:
                w += y[i] * X[i]; k += 1; m += 1
        if m == 0:
            return k


fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.6),
                             gridspec_kw=dict(width_ratios=[1.2, 1]))
# (a)
X, y = make(2, 30, 0.22)
gam, u = best_margin(X, y)
R = np.max(np.linalg.norm(X, axis=1))
t = np.linspace(0, 2 * np.pi, 200)
a1.plot(R * np.cos(t), R * np.sin(t), color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
perp = np.array([-u[1], u[0]])
perp = perp if perp[0] > 0 else -perp
L = 1.3
band = np.array([-L * perp + gam * u, L * perp + gam * u, L * perp - gam * u, -L * perp - gam * u])
a1.fill(band[:, 0], band[:, 1], color=lm.GOLD, alpha=0.22, lw=0)
for off in (gam, -gam):
    p0, p1 = -L * perp + off * u, L * perp + off * u
    a1.plot([p0[0], p1[0]], [p0[1], p1[1]], color=lm.GOLD, lw=0.7, ls=(0, (2, 1.5)))
a1.plot([-L * perp[0], L * perp[0]], [-L * perp[1], L * perp[1]], color=lm.INK, lw=1.3)
P, Nn = X[y > 0], X[y < 0]
a1.scatter(*P.T, s=20, color=lm.ACCENT, edgecolor="white", lw=0.4, zorder=4)
a1.scatter(*Nn.T, s=16, marker="s", facecolor="white", edgecolor=lm.CORAL, lw=0.9, zorder=4)
# R: from the origin to the farthest point
far = X[np.argmax(np.linalg.norm(X, axis=1))]
a1.plot([0, far[0]], [0, far[1]], color=lm.INK, lw=0.9)
mid = 0.5 * far; nrm = np.array([-far[1], far[0]]) / R
a1.text(*(mid + 0.16 * nrm), "$R$", color=lm.INK, fontsize=9.5, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
# u: unit normal of the separating boundary, drawn from a point near the left end
base = -0.55 * perp
a1.annotate("", xy=base + 0.62 * u, xytext=base,
            arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.5, shrinkA=0, shrinkB=0,
                            mutation_scale=9), zorder=7)
a1.text(*(base + 0.5 * u - 0.1 * perp), r"$\mathbf{u}$", color=lm.ACCENT, fontsize=9.5,
        ha="right", va="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
# gamma: half-width of the corridor, at the right end
c = 1.12 * perp
a1.annotate("", xy=c + gam * u, xytext=c,
            arrowprops=dict(arrowstyle="<|-|>", color=lm.WARN, lw=0.9, shrinkA=0, shrinkB=0,
                            mutation_scale=6), zorder=7)
lm.annotate(a1, r"margin $\gamma$", xy=c + 0.5 * gam * u, xytext=(0.45, -1.32), color=lm.WARN)
a1.set_xlim(-1.35, 1.35); a1.set_ylim(-1.35, 1.35); a1.set_aspect("equal")
a1.set_xticks([]); a1.set_yticks([])
a1.spines["left"].set_visible(False); a1.spines["bottom"].set_visible(False)
a1.set_title("(a) radius and margin", loc="left", fontsize=9)
print("panel (a): R", R, "gamma", gam)

# (b)
cols = {2: lm.ACCENT, 10: lm.GREEN, 50: lm.CORAL}
allb = []
for D in (2, 10, 50):
    B, K = [], []
    for m in np.geomspace(0.004, 0.25, 40):
        X, y = make(D, 100, m)
        g, _ = best_margin(X, y)
        R = np.max(np.linalg.norm(X, axis=1))
        B.append((R / g) ** 2); K.append(perceptron(X, y))
    B, K = np.array(B), np.array(K)
    assert np.all(K <= B + 1e-6), "bound violated?!"
    a2.scatter(B, K, s=11, color=cols[D], alpha=0.75, lw=0, label=f"$D={D}$")
    allb += list(B)
lo, hi = min(allb) * 0.7, max(allb) * 1.4
a2.plot([lo, hi], [lo, hi], color=lm.INK, lw=1.0)
a2.set_xscale("log"); a2.set_yscale("log")
a2.set_xlim(lo, hi); a2.set_ylim(0.6, hi)
fig.canvas.draw()
p_lo, p_hi = a2.transData.transform([(lo, lo), (hi, hi)])
rot = np.degrees(np.arctan2(p_hi[1] - p_lo[1], p_hi[0] - p_lo[0]))
a2.text(400, 400 * 1.9, r"mistakes $=(R/\gamma)^2$", rotation=rot, rotation_mode="anchor",
        ha="center", va="bottom", fontsize=7.8, color=lm.INK)
a2.set_xscale("log"); a2.set_yscale("log")
a2.set_xlabel(r"bound $(R/\gamma)^2$")
a2.set_ylabel("mistakes made")
a2.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.2)
a2.set_title("(b) the bound always holds", loc="left", fontsize=9)
fig.subplots_adjust(wspace=0.35)
lm.save(fig, __file__, "ch01_margin")
