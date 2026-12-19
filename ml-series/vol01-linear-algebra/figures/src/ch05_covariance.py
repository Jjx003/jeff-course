"""Chapter 5: covariance matrices as the shape of a data cloud.

Produces
  ch05_cov_sign.pdf    positive, near-zero and negative covariance: the sign of
                       the average product of centred coordinates
  ch05_covariance.pdf  (a) a synthetic cloud of exam scores with its covariance
                       ellipses and eigenvectors; (b) the variance of the data
                       along every unit direction u, computed two ways: directly
                       from the projected points, and as u^T C u.
All data are synthetic (seeded NumPy random numbers).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")

FAINT = "#D5D9DE"
EIG = lm.PURPLE
LBL = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6)


def arrow(ax, start, end, color, lw=1.8, z=6, hw=0.2, hl=0.4):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


def cov(X):
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / len(X)


# ---------------------------------------------------------------------------
def fig_cov_sign():
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((160, 2))
    mixes = [("(a) positive covariance", np.array([[1.0, 0.0], [0.8, 0.6]])),
             ("(b) covariance near zero", np.array([[1.0, 0.0], [0.0, 1.0]])),
             ("(c) negative covariance", np.array([[1.0, 0.0], [-0.8, 0.6]]))]
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.12, top=0.88, wspace=0.08)
    for ax, (title, L) in zip(axes, mixes):
        X = Z @ L.T
        X = X - X.mean(axis=0)
        r = 3.0
        ax.fill_between([0, r], 0, r, color=lm.BLUE, alpha=0.07, lw=0)
        ax.fill_between([-r, 0], -r, 0, color=lm.BLUE, alpha=0.07, lw=0)
        ax.fill_between([-r, 0], 0, r, color=lm.CORAL, alpha=0.07, lw=0)
        ax.fill_between([0, r], -r, 0, color=lm.CORAL, alpha=0.07, lw=0)
        ax.axhline(0, color=lm.GRAY, lw=0.6); ax.axvline(0, color=lm.GRAY, lw=0.6)
        prod = X[:, 0] * X[:, 1]
        ax.scatter(X[:, 0], X[:, 1], s=6, c=np.where(prod > 0, lm.BLUE, lm.CORAL), alpha=0.75,
                   lw=0, zorder=3)
        c = cov(X)[0, 1]
        ax.text(0.5, -0.07, f"average product $= {c:+.2f}$", transform=ax.transAxes,
                ha="center", va="top", fontsize=8)
        for (x, y, t, col) in ((2.6, 2.6, "+", lm.BLUE), (-2.6, -2.6, "+", lm.BLUE),
                               (-2.6, 2.6, "−", lm.CORAL), (2.6, -2.6, "−", lm.CORAL)):
            ax.text(x, y, t, color=col, fontsize=11, ha="center", va="center", fontweight="bold")
        ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=8.5, loc="left", pad=3)
    lm.save(fig, __file__, "ch05_cov_sign")


# ---------------------------------------------------------------------------
def fig_covariance():
    rng = np.random.default_rng(7)
    mean = np.array([62.0, 58.0])
    Ctrue = np.array([[150.0, 95.0], [95.0, 110.0]])
    L = np.linalg.cholesky(Ctrue)
    X = mean + rng.standard_normal((400, 2)) @ L.T
    X = np.clip(X, 2, 100)
    m = X.mean(axis=0)
    C = cov(X)
    w, Q = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, Q = w[order], Q[:, order]
    if Q[0, 0] < 0: Q[:, 0] *= -1
    if Q[1, 1] < 0: Q[:, 1] *= -1
    print("mean", m.round(2), "\nC", C.round(2), "\neig", w.round(2), "\nQ", Q.round(3))

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.9))
    ax = fig.add_axes([0.06, 0.15, 0.40, 0.8])
    ax2 = fig.add_axes([0.58, 0.17, 0.41, 0.70])

    ax.scatter(X[:, 0], X[:, 1], s=5, color=lm.ACCENT, alpha=0.35, lw=0, zorder=2)
    t = np.linspace(0, 2 * np.pi, 200)
    circ = np.column_stack([np.cos(t), np.sin(t)])
    for k, a in ((1, 1.0), (2, 0.55)):
        E = m + k * (circ * np.sqrt(w)) @ Q.T
        ax.plot(E[:, 0], E[:, 1], color=lm.GOLD, lw=1.3, alpha=a, zorder=3)
    for i, col in enumerate((lm.CORAL, lm.GREEN)):
        arrow(ax, m, m + np.sqrt(w[i]) * Q[:, i], col, lw=2.0, z=6, hw=0.22, hl=0.45)
    ax.plot(*m, "o", color=lm.INK, ms=3.5, zorder=7)
    tip1 = m + np.sqrt(w[0]) * Q[:, 0]
    tip2 = m + np.sqrt(w[1]) * Q[:, 1]
    ax.annotate(rf"$\sqrt{{\lambda_1}}\,\mathbf{{q}}_1$, $\lambda_1={w[0]:.0f}$", xy=tip1,
                xytext=(99, 30), color=lm.CORAL, fontsize=8, ha="right", va="center",
                arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkA=2, shrinkB=3,
                                connectionstyle="arc3,rad=0.2"), zorder=8)
    ax.annotate(rf"$\sqrt{{\lambda_2}}\,\mathbf{{q}}_2$, $\lambda_2={w[1]:.0f}$", xy=tip2,
                xytext=(27, 88), color=lm.GREEN, fontsize=8, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=0.8, shrinkA=2, shrinkB=3,
                                connectionstyle="arc3,rad=-0.2"), zorder=8)
    ax.set_xlim(22, 102); ax.set_ylim(20, 96)
    ax.set_aspect("equal")
    ax.set_xlabel("maths score")
    ax.set_ylabel("physics score")
    ax.set_title("(a) 400 students and their covariance ellipses", fontsize=8.5, loc="left", pad=4)

    # (b) variance along each direction
    th = np.linspace(0, 180, 361)
    U = np.column_stack([np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))])
    quad = np.einsum("ij,jk,ik->i", U, C, U)
    ax2.plot(th, quad, color=lm.ACCENT, lw=1.6, zorder=2)
    thd = np.arange(0, 181, 10)
    Ud = np.column_stack([np.cos(np.deg2rad(thd)), np.sin(np.deg2rad(thd))])
    Xc = X - m
    direct = ((Xc @ Ud.T) ** 2).mean(axis=0)
    ax2.plot(thd, direct, "o", color=lm.GOLD, ms=4, mec="white", mew=0.6, zorder=3)
    a1 = np.degrees(np.arctan2(Q[1, 0], Q[0, 0])) % 180
    a2 = np.degrees(np.arctan2(Q[1, 1], Q[0, 1])) % 180
    ax2.plot([a1], [w[0]], "o", color=lm.CORAL, ms=6, mec="white", mew=0.8, zorder=4)
    ax2.plot([a2], [w[1]], "o", color=lm.GREEN, ms=6, mec="white", mew=0.8, zorder=4)
    ax2.axhline(w[0], color=lm.CORAL, lw=0.6, ls=":")
    ax2.axhline(w[1], color=lm.GREEN, lw=0.6, ls=":")
    ax2.text(a1 + 4, w[0] + 6, rf"max $=\lambda_1$ at $\mathbf{{q}}_1$ ({a1:.0f}°)", color=lm.CORAL,
             fontsize=8, va="bottom")
    ax2.text(a2, 6, rf"min $=\lambda_2$ at $\mathbf{{q}}_2$ ({a2:.0f}°)", color=lm.GREEN,
             fontsize=8, va="bottom", ha="center")
    ax2.text(178, 262, "curve: $\\mathbf{u}^{\\mathsf{T}}\\mathbf{C}\\,\\mathbf{u}$\n"
             "dots: variance of the\nprojected points", fontsize=7.5, ha="right", va="top",
             color=lm.INK, linespacing=1.3)
    ax2.set_xlim(0, 180); ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xticklabels([f"{v}°" for v in [0, 45, 90, 135, 180]])
    ax2.set_ylim(0, 270)
    ax2.set_xlabel(r"direction of the unit vector $\mathbf{u}$")
    ax2.set_ylabel(r"variance along $\mathbf{u}$")
    ax2.set_title("(b) spread in every direction", fontsize=8.5, loc="left", pad=4)
    lm.save(fig, __file__, "ch05_covariance")


if __name__ == "__main__":
    fig_cov_sign()
    fig_covariance()
