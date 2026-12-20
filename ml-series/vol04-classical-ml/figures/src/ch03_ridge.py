"""Chapter 3, Sections 3-4: ridge and lasso.
(1) ch03_ridge_fits: ridge-regularised degree-9 polynomials on Chapter 2's ten
    points, for four values of lambda (intercept not penalised).
(2) ch03_shrink: the two penalties, and what each does to a single weight
    when the design is orthonormal (ridge scales, lasso soft-thresholds).
(3) ch03_geometry: constrained view, L2 disc vs L1 diamond, with the actual
    contours of a quadratic loss; solutions found numerically on the boundary.
(4) ch03_paths: ridge and lasso coefficient paths on a synthetic problem with
    8 correlated features of which 3 matter (true w = (3,1.5,0,0,2,0,0,0),
    the design used in Tibshirani's 1996 lasso paper). Lasso by coordinate
    descent."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

lm.setup(accent="A93226")
SIG = 0.2
f_true = lambda x: np.sin(2 * np.pi * x)
xx = np.linspace(0, 1, 20001)


def ch02_data():
    rng2 = np.random.default_rng(3)
    N = 10
    x = np.linspace(0.03, 0.97, N) + rng2.uniform(-0.03, 0.03, N)
    return x, f_true(x) + rng2.normal(0, SIG, N)


def vander(x, M):
    return np.vander(2 * x - 1, M + 1, increasing=True)


def ridge_poly(x, y, M, lam):
    V = vander(x, M)
    P = np.eye(M + 1); P[0, 0] = 0.0          # do not penalise the intercept
    return np.linalg.solve(V.T @ V + lam * P, V.T @ y)


def fig_ridge_fits():
    x, y = ch02_data()
    lams = [0.0, 1e-4, 1e-2, 1.0]
    labs = [r"(a) $\lambda = 0$", r"(b) $\lambda = 10^{-4}$", r"(c) $\lambda = 10^{-2}$", r"(d) $\lambda = 1$"]
    fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.85), sharey=True)
    for ax, lam, lab in zip(axs, lams, labs):
        w = ridge_poly(x, y, 9, lam)
        te = np.mean((vander(xx, 9) @ w - f_true(xx)) ** 2) + SIG ** 2
        print(f"lambda {lam:g}: test MSE {te:.4f}, |w| {np.linalg.norm(w):.2f}, w = {np.round(w, 2)}")
        ax.plot(xx, f_true(xx), color=lm.GRAY, lw=0.9, ls=(0, (4, 2)))
        ax.plot(xx, vander(xx, 9) @ w, color=lm.ACCENT, lw=1.7)
        ax.scatter(x, y, s=12, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.4)
        ax.set_ylim(-1.7, 1.7); ax.set_xlim(-0.02, 1.02)
        ax.set_title(lab, loc="left", fontsize=8.5)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("$x$")
        ax.text(0.98, 1.42, f"test {te:.3f}", fontsize=7.2, ha="right", color="#555")
        ax.text(0.03, -1.6, f"$\\Vert\\mathbf{{w}}\\Vert$ = {np.linalg.norm(w):.1f}", fontsize=7.2, ha="left", color="#555")
    axs[0].set_ylabel("$y$")
    fig.tight_layout(w_pad=0.4)
    lm.save(fig, __file__, "ch03_ridge_fits")


def fig_ridge_biasvar():
    """Exact squared bias and variance of the ridge-regularised degree-9 fit
    (fixed design at Chapter 2's ten inputs, noise redrawn), versus lambda."""
    x, _ = ch02_data()
    xg = np.linspace(0, 1, 20001)
    P = np.eye(10); P[0, 0] = 0.0
    lams = np.logspace(-9, 2, 89)
    B2, VAR = [], []
    for lam in lams:
        A = vander(xg, 9) @ np.linalg.solve(vander(x, 9).T @ vander(x, 9) + lam * P, vander(x, 9).T)
        B2.append(np.mean((A @ f_true(x) - f_true(xg)) ** 2))
        VAR.append(SIG ** 2 * np.mean((A ** 2).sum(1)))
    B2, VAR = np.array(B2), np.array(VAR)
    TOT = B2 + VAR + SIG ** 2
    j = int(np.argmin(TOT))
    print(f"ridge bias-var: best lambda {lams[j]:.2e}, total {TOT[j]:.4f} (bias2 {B2[j]:.4f}, var {VAR[j]:.4f});"
          f" lambda->0 total {TOT[0]:.3f}; lambda=100 total {TOT[-1]:.3f}")
    fig, ax = lm.figure("text", aspect=0.58)
    ax.plot(lams, TOT, color=lm.INK, lw=2.0)
    ax.plot(lams, np.maximum(B2, 1e-9), color=lm.BLUE, lw=1.6)
    ax.plot(lams, VAR, color=lm.CORAL, lw=1.6)
    ax.axhline(SIG ** 2, color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 5); ax.set_xlim(lams[0], lams[-1])
    ax.set_xlabel(r"penalty strength $\lambda$")
    ax.set_ylabel("expected squared error")
    ax.plot([lams[j]], [TOT[j]], "o", color=lm.INK, ms=4.5, mec="white", mew=0.6, zorder=5)
    lm.annotate(ax, f"best $\\lambda \\approx {lams[j]:.3f}$".replace("0.0", "0.0"), xy=(lams[j], TOT[j]), xytext=(2e-4, 0.42))
    ax.text(3e-8, 3.0, "expected test error", fontsize=8.5, color=lm.INK)
    ax.text(2.0, 0.0135, r"bias$^2$", fontsize=8.5, color=lm.BLUE, ha="center")
    ax.text(1e-4, 0.0135, "variance", fontsize=8.5, color=lm.CORAL, ha="center")
    ax.text(2e-9, SIG ** 2 * 0.80, r"noise $\sigma^2$", fontsize=8, color="#666", va="top")
    ax.text(lams[0] * 1.5, 2.2e-3, r"$\leftarrow$ wiggly, degree-9 fit", fontsize=7.5, color="#777")
    ax.text(lams[-1] / 1.5, 2.6, r"nearly flat fit $\rightarrow$", fontsize=7.5, color="#777", ha="right")
    fig.tight_layout()
    lm.save(fig, __file__, "ch03_ridge_biasvar")


def soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def fig_shrink():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5))
    ax = axs[0]
    w = np.linspace(-1.5, 1.5, 801)
    ax.plot(w, w ** 2, color=lm.BLUE, lw=1.8)
    ax.plot(w, np.abs(w), color=lm.CORAL, lw=1.8)
    ax.text(1.55, 2.25, r"$w^2$" + "\n(ridge)", color=lm.BLUE, fontsize=8.5, ha="left", va="center")
    ax.text(1.55, 1.5, r"$|w|$" + "\n(lasso)", color=lm.CORAL, fontsize=8.5, ha="left", va="center")
    ax.set_xlim(-1.5, 2.1); ax.set_ylim(-0.08, 2.5)
    ax.spines["bottom"].set_bounds(-1.5, 1.5)
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    ax.axhline(0, color="#999", lw=0.6, xmax=3.0 / 3.6); ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("weight $w$"); ax.set_ylabel("penalty")
    ax.text(-0.62, 2.3, "flat bottom:\nslope $2w \\to 0$", color=lm.BLUE, fontsize=7.8, va="top", ha="center")
    ax.annotate("", xy=(-0.12, 0.02), xytext=(-0.55, 1.62),
                arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=0.8, shrinkB=2, connectionstyle="arc3,rad=0.25"))
    ax.text(0.62, 2.3, "corner:\nslope jumps\n$-1 \\to +1$", color=lm.CORAL, fontsize=7.8, va="top", ha="center")
    ax.annotate("", xy=(0.02, 0.03), xytext=(0.55, 1.38),
                arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkB=2, connectionstyle="arc3,rad=-0.25"))
    ax.set_title("(a) the two penalties", loc="left", fontsize=9)
    ax = axs[1]
    lam = 2.0
    z = np.linspace(-4.5, 4.5, 901)
    ax.plot(z, z, color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
    ax.plot(z, z / (1 + lam), color=lm.BLUE, lw=1.8)
    ax.plot(z, soft(z, lam / 2), color=lm.CORAL, lw=1.8)
    ax.axvspan(-lam / 2, lam / 2, color=lm.CORAL, alpha=0.08, lw=0)
    ax.axhline(0, color="#999", lw=0.6); ax.axvline(0, color="#999", lw=0.6)
    ols = np.array([4.0, -2.5, 1.0, 0.3])
    ax.scatter(ols, ols / (1 + lam), s=18, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.5)
    ax.scatter(ols, soft(ols, lam / 2), s=18, color=lm.CORAL, zorder=5, edgecolor="white", lw=0.5)
    ax.text(3.2, 3.85, "no penalty", color="#777", fontsize=7.8, ha="right")
    ax.text(3.0, 0.3, "ridge", color=lm.BLUE, fontsize=8.5, ha="center")
    ax.text(2.05, 1.75, "lasso", color=lm.CORAL, fontsize=8.5, ha="center")
    ax.text(0, -3.4, "dead zone:\nset to exactly 0", color="#b0432a", fontsize=7.5, ha="center")
    ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.0, 4.3)
    ax.set_xlabel(r"least-squares weight $\hat w_j$")
    ax.set_ylabel("regularised weight")
    ax.set_title(r"(b) orthonormal features, $\lambda = 2$", loc="left", fontsize=9)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch03_shrink")


def boundary_min(A, wh, kind, n=400001):
    th = np.linspace(0, 2 * np.pi, n)
    c = np.c_[np.cos(th), np.sin(th)]
    W = c if kind == 2 else c / np.abs(c).sum(1, keepdims=True)
    D = W - wh
    L = np.einsum("ij,jk,ik->i", D, A, D)
    i = L.argmin()
    return W[i], L[i]


def fig_geometry():
    ang = np.deg2rad(-75)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    A = R @ np.diag([1.0, 3.0]) @ R.T
    wh = np.array([1.5, 1.2])
    G1, G2 = np.meshgrid(np.linspace(-1.6, 2.4, 500), np.linspace(-1.5, 2.2, 500))
    D = np.stack([G1 - wh[0], G2 - wh[1]], -1)
    Z = np.einsum("...i,ij,...j->...", D, A, D)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.85))
    for ax, kind, lab in zip(axs, [2, 1], [r"(a) ridge: $\Vert\mathbf{w}\Vert_2 \leq 1$",
                                          r"(b) lasso: $\Vert\mathbf{w}\Vert_1 \leq 1$"]):
        wstar, Lstar = boundary_min(A, wh, kind)
        print(f"L{kind} constrained solution: {np.round(wstar, 4)}")
        if kind == 2:
            ax.add_patch(Circle((0, 0), 1, fc=lm.BLUE, alpha=0.16, ec=lm.BLUE, lw=1.4))
            col = lm.BLUE
        else:
            ax.add_patch(Polygon([(1, 0), (0, 1), (-1, 0), (0, -1)], closed=True,
                                 fc=lm.CORAL, alpha=0.16, ec=lm.CORAL, lw=1.4))
            col = lm.CORAL
        levels = sorted(set([0.05, 0.2, 0.45]) | {Lstar})
        ax.contour(G1, G2, Z, levels=[l for l in levels if l < Lstar], colors=lm.GRAY, linewidths=0.7)
        ax.contour(G1, G2, Z, levels=[Lstar], colors=lm.INK, linewidths=1.3)
        ax.contour(G1, G2, Z, levels=[Lstar * 1.9, Lstar * 3.0], colors=lm.GRAY, linewidths=0.6, alpha=0.6)
        ax.plot(*wh, marker="o", ms=5, color=lm.INK)
        ax.text(wh[0] + 0.1, wh[1] - 0.05, r"$\hat{\mathbf{w}}_{\mathrm{LS}}$", fontsize=8.5,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
        ax.plot(*wstar, marker="*", ms=11, color=lm.GOLD, mec=lm.INK, mew=0.6, zorder=6)
        ax.axhline(0, color="#999", lw=0.6); ax.axvline(0, color="#999", lw=0.6)
        ax.set_xlim(-1.6, 2.4); ax.set_ylim(-1.5, 2.2)
        ax.set_aspect("equal")
        ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
        ax.set_title(lab, loc="left", fontsize=9)
        if kind == 2:
            lm.annotate(ax, f"solution ({wstar[0]:.2f}, {wstar[1]:.2f}):\nboth weights nonzero",
                        xy=tuple(wstar), xytext=(-1.5, 1.75), color=col,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
        else:
            lm.annotate(ax, "solution (1, 0):\n$w_2$ is exactly zero",
                        xy=tuple(wstar), xytext=(0.45, -1.25), color=col,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch03_geometry")


def lasso_cd(X, y, lam, w=None, iters=500):
    """Minimise ||y - X w||^2 + lam * ||w||_1 by coordinate descent."""
    N, D = X.shape
    w = np.zeros(D) if w is None else w.copy()
    sq = (X ** 2).sum(0)
    r = y - X @ w
    for _ in range(iters):
        for j in range(D):
            r += X[:, j] * w[j]                     # residual without feature j
            rho = X[:, j] @ r
            w[j] = soft(rho, lam / 2) / sq[j]
            r -= X[:, j] * w[j]
    return w


def tibshirani_data(N=40, seed=4, sigma=3.0):
    rng = np.random.default_rng(seed)
    D = 8
    C = 0.5 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))
    X = rng.multivariate_normal(np.zeros(D), C, N)
    beta = np.array([3, 1.5, 0, 0, 2, 0, 0, 0.0])
    y = X @ beta + rng.normal(0, sigma, N)
    X = (X - X.mean(0)) / X.std(0)                  # standardise
    y = y - y.mean()
    return X, y, beta


def fig_paths():
    X, y, beta = tibshirani_data()
    N, D = X.shape
    lams = np.logspace(-1, 3.4, 140)
    Wr = np.array([np.linalg.solve(X.T @ X + l * np.eye(D), X.T @ y) for l in lams])
    Wl = []
    w = np.zeros(D)
    for l in lams[::-1]:                             # warm starts from large lambda
        w = lasso_cd(X, y, l, w, iters=300)
        Wl.append(w.copy())
    Wl = np.array(Wl[::-1])
    print("OLS:", np.round(np.linalg.lstsq(X, y, rcond=None)[0], 3))
    print("lambda_max for lasso = 2 max|X^T y| =", round(2 * np.abs(X.T @ y).max(), 2))
    cols = {0: lm.ACCENT, 1: lm.BLUE, 4: lm.GREEN}
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6), sharey=True)
    for ax, W, lab in zip(axs, [Wr, Wl], ["(a) ridge", "(b) lasso"]):
        for j in range(D):
            c = cols.get(j, lm.GRAY)
            ax.plot(lams, W[:, j], color=c, lw=1.7 if j in cols else 1.0, alpha=1 if j in cols else 0.8)
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlim(lams[0], lams[-1])
        ax.set_xlabel(r"penalty strength $\lambda$")
        ax.set_title(lab, loc="left", fontsize=9)
        ax.text(0.115, W[0, 0] + 0.12, "$w_1$", color=cols[0], fontsize=8)
        ax.text(0.115, W[0, 1] + 0.12, "$w_2$", color=cols[1], fontsize=8)
        ax.text(0.115, W[0, 4] + 0.12, "$w_5$", color=cols[4], fontsize=8)
    for j in cols:
        nz = np.nonzero(np.abs(Wl[:, j]) > 1e-9)[0]
        lj = lams[nz.max()]
        axs[1].plot([lj], [0], marker="o", ms=3.5, color=cols[j], zorder=5)
        print(f"lasso: w_{j+1} becomes nonzero below lambda = {lj:.0f}")
    axs[0].set_ylabel("fitted weight")
    axs[0].set_ylim(-1.75, 4.4)
    axs[0].text(2.2e3, -1.68, "the five irrelevant features (grey)\nshrink, but are never exactly 0", fontsize=7.5, color="#666", ha="right")
    axs[1].text(2.2e3, -1.68, "irrelevant features are exactly 0\nfor all but the smallest $\\lambda$", fontsize=7.5, color="#666", ha="right")
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch03_paths")


if __name__ == "__main__":
    fig_ridge_fits()
    fig_ridge_biasvar()
    fig_shrink()
    fig_geometry()
    fig_paths()
