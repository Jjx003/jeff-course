"""Ch 5: the KL-regularised objective on the probability simplex.

Three possible responses A, B, C with pi_ref = (0.5, 0.3, 0.2) and rewards
r = (0, 1, 2) (the numbers of Example 5.x). Every policy is a point in the
triangle. Colour and contours show J(pi) = E_pi[r] - beta KL(pi || pi_ref),
computed directly on a fine grid. The white dot is pi_ref, the star is the
closed-form optimum pi* = pi_ref exp(r / beta) / Z, and the curve is the
path of pi*_beta as beta runs from 100 to 0.05.
(a) beta = 1; (b) beta = 0.3. The grid maximum is checked against pi*.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.tri as mtri
import lmstyle as lm

lm.setup(accent="2E86C1")
ref = np.array([0.5, 0.3, 0.2])
r = np.array([0.0, 1.0, 2.0])
V = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])   # A, B, C


def to_xy(p):
    return np.asarray(p) @ V


def opt(b):
    w = ref * np.exp(r / b)
    return w / w.sum()


n = 260
P = []
for i in range(n + 1):
    for j in range(n + 1 - i):
        P.append([i, j, n - i - j])
P = np.array(P, float) / n
P = np.clip(P, 1e-9, 1)
P /= P.sum(1, keepdims=True)
XY = P @ V
tri = mtri.Triangulation(XY[:, 0], XY[:, 1])

fig, axes = lm.figure("wide", aspect=0.44, ncols=2, gridspec_kw=dict(wspace=0.02))
path = np.array([to_xy(opt(b)) for b in np.geomspace(100, 0.05, 300)])
for ax, b, tag in zip(axes, [1.0, 0.3], ["(a)", "(b)"]):
    J = P @ r - b * (P * np.log(P / ref)).sum(1)
    ps = opt(b)
    Jmax = b * np.log((ref * np.exp(r / b)).sum())
    k = J.argmax()
    assert np.abs(P[k] - ps).max() < 0.01 and abs(J[k] - Jmax) < 1e-3
    lev = np.linspace(Jmax - 2.2, Jmax, 12)
    ax.tricontourf(tri, np.maximum(J, Jmax - 2.2), levels=lev, cmap=lm.cmap(), alpha=0.9)
    ax.tricontour(tri, J, levels=lev[:-1], colors="white", linewidths=0.5, alpha=0.8)
    ax.plot(*np.vstack([V, V[:1]]).T, color="#666666", lw=0.8)
    ax.plot(path[:, 0], path[:, 1], color=lm.GOLD, lw=1.4, zorder=4)
    ax.plot(*to_xy(ref), "o", ms=6, mfc="white", mec=lm.INK, mew=0.8, zorder=5)
    ax.plot(*to_xy(ps), "*", ms=11, color=lm.CORAL, mec="white", mew=0.6, zorder=6)
    for v, lab, off in zip(V, ["A  ($r=0$)", "B  ($r=1$)", "C  ($r=2$)"],
                           [(0, -0.075), (0, -0.075), (0, 0.035)]):
        ax.text(v[0] + off[0], v[1] + off[1], lab, ha="center", fontsize=8)
    q = to_xy(ref)
    ax.annotate(r"$\pi_{\mathrm{ref}}$", xy=q, xytext=(q[0] - 0.2, q[1] + 0.13),
                fontsize=8.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6))
    q = to_xy(ps)
    ax.annotate(r"$\pi^\star$" + f" = ({ps[0]:.2f}, {ps[1]:.2f}, {ps[2]:.2f})", xy=q,
                xytext=(q[0] + 0.12, q[1] + (0.1 if b == 1 else -0.12)), fontsize=8, color=lm.CORAL,
                arrowprops=dict(arrowstyle="-", color=lm.CORAL, lw=0.6))
    ax.set_title(rf"{tag} $\beta = {b:g}$", loc="left", fontsize=8.5)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-0.2, 1.2); ax.set_ylim(-0.13, 0.95)
    print(b, ps.round(3), "J*", round(Jmax, 3))
axes[0].text(0.08, 0.62, r"path of $\pi^\star_\beta$" + "\nas $\\beta$ shrinks", color=lm.WARN,
             fontsize=7.5, ha="center")
lm.save(fig, __file__, "ch05_simplex")
