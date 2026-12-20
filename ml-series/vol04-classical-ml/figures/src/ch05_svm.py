"""Chapter 5: support vector machines.
All fits are computed here by solving the SVM dual
    max_a  sum(a) - 1/2 a^T (yy^T * K) a   s.t.  0 <= a_n <= C,  sum a_n y_n = 0
with SLSQP (small problems, so a general-purpose solver is fine).
Labels are y in {-1, +1}; class -1 is drawn blue, class +1 coral.
Figures:
  ch05_many_lines  (a) many separating lines; (b) the maximum-margin one.
  ch05_four_points the four-point worked example, with its dual variables (margin).
  ch05_hinge       hinge, logistic and 0-1 losses against the margin z = y f(x).
  ch05_kkt         (a) a soft-margin fit with points coloured by zone;
                   (b) the dual variables alpha_n, which mirror the zones.
  ch05_soft_c      the same overlapping data for C = 0.02, 1, 100.
  ch05_rbf_width   an RBF-kernel SVM on two moons for three lengthscales.
All data are synthetic (seeded)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import lmstyle as lm

lm.setup(accent="A93226")
NEG, POS = lm.BLUE, lm.CORAL


# ------------------------------------------------------------------ solver
def linear_k(A, B):
    return A @ B.T


def rbf_k(ell):
    def k(A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * ell ** 2))
    return k


def svm_dual(X, y, C=None, kernel=linear_k):
    """Return alpha, b, and a decision function f(Z)."""
    N = len(y)
    K = kernel(X, X)
    Q = np.outer(y, y) * K
    ub = None if C is None else C
    res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(N),
                   jac=lambda a: Q @ a - 1.0, bounds=[(0, ub)] * N,
                   constraints=[{"type": "eq", "fun": lambda a: a @ y, "jac": lambda a: y}],
                   method="SLSQP", options=dict(ftol=1e-12, maxiter=2000))
    a = res.x
    a[a < 1e-7] = 0.0
    if C is not None:
        a[a > C - 1e-7 * max(1, C)] = C
    tol = 1e-6 * (1 if C is None else max(1.0, C))
    free = (a > tol) if C is None else ((a > tol) & (a < C - tol))
    if not free.any():
        free = a > tol
    g = K @ (a * y)
    b = np.mean(y[free] - g[free])

    def f(Z):
        return kernel(Z, X) @ (a * y) + b
    return a, b, f


# ------------------------------------------------------------------ helpers
def grid(lim, n=400):
    g1 = np.linspace(*lim[0], n); g2 = np.linspace(*lim[1], n)
    G1, G2 = np.meshgrid(g1, g2)
    return G1, G2, np.c_[G1.ravel(), G2.ravel()]


def draw_points(ax, X, y, s=16, zorder=4):
    for lab, col, mk in ((-1, NEG, "o"), (1, POS, "o")):
        m = y == lab
        ax.scatter(X[m, 0], X[m, 1], s=s, color=col, edgecolor="white", lw=0.5,
                   marker=mk, zorder=zorder)


def ring(ax, P, s=70, color=lm.INK):
    ax.scatter(P[:, 0], P[:, 1], s=s, facecolor="none", edgecolor=color, lw=0.9, zorder=5)


def street(ax, f, lim, shade=True, lw=1.6):
    G1, G2, G = grid(lim)
    F = f(G).reshape(G1.shape)
    if shade:
        ax.contourf(G1, G2, F, levels=[-1, 1], colors=["#EDE7DF"], alpha=0.9, zorder=0)
        ax.contourf(G1, G2, np.tanh(F / 2), levels=np.linspace(-1, 1, 21),
                    cmap=lm.cmap("diverging"), alpha=0.16, zorder=0)
    ax.contour(G1, G2, F, levels=[-1, 1], colors=[NEG, POS], linewidths=0.9,
               linestyles="dashed", zorder=2)
    ax.contour(G1, G2, F, levels=[0], colors=lm.INK, linewidths=lw, zorder=3)
    return F


def tidy(ax, lim, title=None, labels=True):
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if labels:
        ax.set_xlabel("$x_1$", labelpad=2); ax.set_ylabel("$x_2$", labelpad=2)
    if title:
        ax.set_title(title, fontsize=8.5, loc="left")


def blobs(rng, n, c0, c1, sd):
    X = np.vstack([rng.normal(c0, sd, (n, 2)), rng.normal(c1, sd, (n, 2))])
    y = np.r_[-np.ones(n), np.ones(n)]
    return X, y


# ------------------------------------------------------------------ many lines
def fig_many_lines():
    rng = np.random.default_rng(7)
    X, y = blobs(rng, 14, (-1.25, -0.55), (1.15, 0.75), 0.48)
    lim = ((-3.0, 3.0), (-2.4, 2.6))
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.9), gridspec_kw=dict(wspace=0.12))
    # (a) a fan of separating lines, found by random search
    ax = axs[0]
    xs = np.linspace(*lim[0], 2)
    found = []
    for ang in np.linspace(-0.2, 1.9, 400):
        w = np.array([np.cos(ang), np.sin(ang)])
        s = X @ w
        lo, hi = s[y < 0].max(), s[y > 0].min()
        if hi > lo:
            for t in (0.12, 0.5, 0.88):
                found.append((w, -(lo + t * (hi - lo)), ang, t))
    pick = [found[i] for i in np.linspace(0, len(found) - 1, 9).astype(int)]
    for w, b, ang, t in pick:
        ax.plot(xs, -(w[0] * xs + b) / w[1], color=lm.GRAY, lw=0.9, alpha=0.85, zorder=1)
    draw_points(ax, X, y)
    tidy(ax, lim, "(a) every grey line separates the data")
    ax.text(2.85, -2.2, "all have zero\ntraining error", ha="right", fontsize=7.5, color="#555555",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
    # (b) maximum margin
    ax = axs[1]
    a, b, f = svm_dual(X, y)
    w = (a * y) @ X
    print("many_lines: w =", w, "b =", b, "margin =", 1 / np.linalg.norm(w), "SVs:", int((a > 0).sum()))
    street(ax, f, lim)
    draw_points(ax, X, y)
    ring(ax, X[a > 0])
    # margin arrow from the boundary to the +1 edge
    u = w / np.linalg.norm(w)
    p0 = -b * w / (w @ w) + np.array([-u[1], u[0]]) * 1.7
    m = 1 / np.linalg.norm(w)
    ax.annotate("", xy=p0 + m * u, xytext=p0 - m * u,
                arrowprops=dict(arrowstyle="<|-|>", color=lm.INK, lw=0.9, shrinkA=0, shrinkB=0))
    tdir = np.array([-u[1], u[0]])
    if tdir[1] < 0:
        tdir = -tdir
    ax.text(*(p0 + 0.3 * tdir - 0.42 * u), "the street", fontsize=7.5, color=lm.INK, ha="center", va="center",
            rotation=np.degrees(np.arctan2(u[1], u[0])),
            bbox=dict(boxstyle="round,pad=0.12", fc="#EDE7DF", ec="none"))
    sv = X[(a > 0) & (y > 0)][0]
    lm.annotate(ax, "support\nvectors", sv + np.array([0.08, 0.05]), (2.05, -1.55), color=lm.INK)
    tidy(ax, lim, "(b) the one with the widest street")
    lm.save(fig, __file__, "ch05_many_lines")


# ------------------------------------------------------------------ four points (margin)
def fig_four_points():
    """Examples 5.1-5.2: A=(0,0), B=(2,0) negative; P=(1,2), Q=(3,3) positive."""
    X = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0], [3.0, 3.0]])
    y = np.array([-1.0, -1.0, 1.0, 1.0])
    a, b, f = svm_dual(X, y)
    w = (a * y) @ X
    print("four points: alpha =", a.round(4), " w =", w.round(4), " b =", round(b, 4))
    assert np.allclose(a, [0.25, 0.25, 0.5, 0.0], atol=1e-4) and np.allclose(w, [0, 1], atol=1e-4)
    fig, ax = lm.figure("margin", aspect=1.0)
    xs = np.array([-0.8, 3.8])
    ax.fill_between(xs, 0, 2, color="#EDE7DF", lw=0, zorder=0)
    ax.plot(xs, [0, 0], color=NEG, lw=0.9, ls="--")
    ax.plot(xs, [2, 2], color=POS, lw=0.9, ls="--")
    ax.plot(xs, [1, 1], color=lm.INK, lw=1.4)
    draw_points(ax, X, y, s=26)
    ring(ax, X[a > 0], s=85)
    names = ["A", "B", "P", "Q"]
    labs = ["1/4", "1/4", "1/2", "0"]
    offs = [(0.0, -0.62), (0.0, -0.62), (-0.55, 0.3), (-0.75, 0.05)]
    for (px, py), nm, lb, (dx, dy) in zip(X, names, labs, offs):
        ax.text(px + dx, py + dy, f"$\\alpha_{nm}$ = {lb}", fontsize=7.5, color=lm.INK, ha="center")
    ax.text(3.75, 1.07, "$x_2 = 1$", fontsize=7.5, ha="right", va="bottom", color=lm.INK)
    ax.set_xlim(-0.8, 3.8); ax.set_ylim(-0.85, 3.6); ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
    ax.tick_params(labelsize=7)
    lm.save(fig, __file__, "ch05_four_points")


# ------------------------------------------------------------------ hinge loss
def fig_hinge():
    fig, ax = lm.figure("text", aspect=0.5)
    z = np.linspace(-2.5, 3.0, 600)
    ax.axvspan(-2.5, 0, color=lm.CORAL, alpha=0.07, lw=0)
    ax.axvspan(0, 1, color=lm.GOLD, alpha=0.12, lw=0)
    ax.axvspan(1, 3.0, color=lm.GREEN, alpha=0.07, lw=0)
    ax.plot(z, (z <= 0).astype(float), color=lm.GRAY, lw=1.2, drawstyle="steps-post")
    ax.plot(z, np.log1p(np.exp(-z)), color=lm.BLUE, lw=1.5)
    ax.plot(z, np.maximum(0, 1 - z), color=lm.ACCENT, lw=2.2)
    ax.set_xlim(-2.5, 3.0); ax.set_ylim(-0.05, 3.2)
    ax.set_xlabel("margin $z = y\\,f(\\mathbf{x})$")
    ax.set_ylabel("loss on one example")
    ax.text(-0.9, 3.0, "wrong side", fontsize=7.5, color=lm.CORAL, va="top", ha="center")
    ax.text(0.5, 3.0, "inside\nthe street", fontsize=7.5, color=lm.WARN, ha="center", va="top")
    ax.text(2.9, 3.0, "safely outside", fontsize=7.5, color=lm.GREEN, ha="right", va="top")
    ax.text(-0.95, 2.45, "hinge  $\\max(0, 1-z)$", color=lm.ACCENT, fontsize=8, ha="left", va="center")
    ax.text(-2.42, 1.5, "logistic\n$\\ln(1+e^{-z})$", color=lm.BLUE, fontsize=8, ha="left")
    ax.text(-2.42, 0.85, "0\u20131", color="#666666", fontsize=8)
    lm.annotate(ax, "exactly zero:\nno push at all", (2.0, 0.0), (1.55, 0.95), color=lm.ACCENT)
    lm.save(fig, __file__, "ch05_hinge")


# ------------------------------------------------------------------ zones and alphas
def overlap_data(seed=8, n=30, sd=0.8):
    rng = np.random.default_rng(seed)
    return blobs(rng, n, (-0.95, -0.45), (0.95, 0.45), sd)


def fig_kkt():
    X, y = overlap_data()
    C = 1.0
    a, b, f = svm_dual(X, y, C=C)
    z = y * f(X)
    lim = ((-3.1, 3.1), (-2.7, 2.7))
    zone = np.where(z < 0, 2, np.where(z < 1 - 1e-4, 1, 0))
    zone[(np.abs(z - 1) < 1e-3)] = 3      # exactly on the edge of the street
    print("kkt: counts safe/inside/wrong/edge:", [(zone == k).sum() for k in range(4)])
    print("kkt: alpha=0:", (a == 0).sum(), " 0<alpha<C:", ((a > 0) & (a < C)).sum(), " alpha=C:", (a == C).sum())
    zcol = {0: lm.GREEN, 1: lm.GOLD, 2: lm.INK, 3: lm.PURPLE}
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                            gridspec_kw=dict(wspace=0.22, width_ratios=[1, 1.25]))
    ax = axs[0]
    street(ax, f, lim)
    draw_points(ax, X, y, s=13)
    for k in (1, 2, 3):
        m = zone == k
        ax.scatter(X[m, 0], X[m, 1], s=62, facecolor="none", edgecolor=zcol[k],
                   lw=1.3 if k != 2 else 1.6, zorder=5)
    tidy(ax, lim, "(a) a soft-margin fit, $C = 1$")
    # (b) alphas, sorted by margin
    ax = axs[1]
    order = np.argsort(z)
    zz, aa, kk = z[order], a[order], zone[order]
    for i, (zi, ai, ki) in enumerate(zip(zz, aa, kk)):
        ax.plot([zi, zi], [0, ai], color=zcol[ki], lw=1.0)
        ax.scatter([zi], [ai], s=12, color=zcol[ki], zorder=3, edgecolor="white", lw=0.3)
    ax.axhline(C, color="#777777", lw=0.7, ls=":")
    ax.vlines([0, 1], -0.06, 1.06, color="#999999", lw=0.6)
    ax.text(zz.max() + 0.05, C, "$C$", va="center", fontsize=8)
    ax.set_xlabel("margin $z_n = y_n f(\\mathbf{x}_n)$")
    ax.set_ylabel("$\\alpha_n$", labelpad=2)
    ax.set_ylim(-0.06, 1.3)
    ax.set_title("(b) the dual variables mirror the zones", fontsize=8.5, loc="left")
    ax.text(-1.25, 1.13, "wrong side: $\\alpha_n = C$", color=lm.INK, fontsize=7.5, ha="left")
    lm.annotate(ax, "inside the street: $\\alpha_n = C$", (0.75, 1.02), (2.3, 1.17), color=lm.WARN)
    ax.text(3.2, 0.14, "safely outside: $\\alpha_n = 0$", color=lm.GREEN, fontsize=7.5, ha="center")
    edge = np.where(kk == 3)[0]
    if len(edge):
        i = edge[len(edge) // 2]
        lm.annotate(ax, "on the edge:\n$0 < \\alpha_n < C$", (zz[i], aa[i]), (2.0, 0.5), color=lm.PURPLE)
    lm.save(fig, __file__, "ch05_kkt")


def fig_soft_c():
    X, y = overlap_data()
    lim = ((-3.1, 3.1), (-2.7, 2.7))
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.3), gridspec_kw=dict(wspace=0.08))
    for ax, C in zip(axs, (0.02, 1.0, 100.0)):
        a, b, f = svm_dual(X, y, C=C)
        w = (a * y) @ X
        print(f"soft C={C}: margin={1/np.linalg.norm(w):.3f} SVs={(a>0).sum()} train err={np.mean(np.sign(f(X))!=y):.3f}")
        street(ax, f, lim)
        draw_points(ax, X, y, s=12)
        ring(ax, X[a > 0], s=45, color="#555555")
        tidy(ax, lim, f"$C = {C:g}$", labels=False)
        ax.text(3.0, -2.6, f"{(a > 0).sum()} support vectors", ha="right", fontsize=7.5, color="#333333",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
    lm.save(fig, __file__, "ch05_soft_c")


# ------------------------------------------------------------------ RBF on moons
def moons(rng, n=50, noise=0.17):
    t = rng.uniform(0, np.pi, n)
    A = np.c_[np.cos(t), np.sin(t)]
    t = rng.uniform(0, np.pi, n)
    B = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([A, B]) + rng.normal(0, noise, (2 * n, 2))
    y = np.r_[-np.ones(n), np.ones(n)]
    return X, y


def fig_rbf_width():
    rng = np.random.default_rng(4)
    X, y = moons(rng)
    Xt, yt = moons(np.random.default_rng(99), n=1000)
    lim = ((-1.6, 2.6), (-1.25, 1.75))
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95), gridspec_kw=dict(wspace=0.06))
    for ax, ell, name in zip(axs, (0.08, 0.5, 3.0), ("too narrow", "about right", "too wide")):
        a, b, f = svm_dual(X, y, C=10.0, kernel=rbf_k(ell))
        tr = np.mean(np.sign(f(X)) != y); te = np.mean(np.sign(f(Xt)) != yt)
        print(f"rbf ell={ell}: SVs={(a>0).sum()} train err={tr:.3f} test err={te:.3f}")
        street(ax, f, lim, lw=1.4)
        draw_points(ax, X, y, s=10)
        ring(ax, X[a > 0], s=34, color="#555555")
        tidy(ax, lim, f"$\\ell = {ell:g}$: {name}", labels=False)
        ax.text(2.55, -1.18, f"test error {100*te:.0f}%", ha="right", fontsize=7, color="#333333",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    lm.save(fig, __file__, "ch05_rbf_width")


if __name__ == "__main__":
    fig_many_lines()
    fig_four_points()
    fig_hinge()
    fig_kkt()
    fig_soft_c()
    fig_rbf_width()
