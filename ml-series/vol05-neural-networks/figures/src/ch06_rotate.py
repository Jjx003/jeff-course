"""Chapter 6: Adam's per-parameter scaling only sees the axes.
Quadratic bowl f = 1/2 (theta - 0)^T H (theta - 0) with eigenvalues 1 and 100.
(a) valley aligned with the axes, H = diag(1, 100) (steep direction = theta_2)
(b) the same valley rotated by 45 degrees.
Exact gradients (no noise). Adam (eta = 0.05, default betas) and gradient
descent (eta = 0.019, just under 2/lambda_max = 0.02), 50 steps each from the
same distance to the minimum."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
lmin, lmax = 1.0, 100.0
K = 50


def H_of(angle):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([lmin, lmax]) @ R.T, R


def adam(H, x0, eta=0.05, b1=0.9, b2=0.999, eps=1e-8):
    x = x0.copy(); m = np.zeros(2); v = np.zeros(2); out = [x.copy()]
    for k in range(1, K + 1):
        g = H @ x
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        x = x - eta * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps)
        out.append(x.copy())
    return np.array(out)


def gd(H, x0, eta=0.019):
    x = x0.copy(); out = [x.copy()]
    for k in range(K):
        x = x - eta * (H @ x); out.append(x.copy())
    return np.array(out)


fig, axes = lm.figure("wide", aspect=0.34, ncols=3, gridspec_kw=dict(wspace=0.18, width_ratios=[1, 1, 1.25]))
curves = {}
for ax, ang, title in [(axes[0], 0.0, "(a) valley along the axes"),
                       (axes[1], np.pi / 4, "(b) rotated $45^\\circ$")]:
    H, R = H_of(ang)
    x0 = R @ np.array([-2.25, 0.3])          # same point in the valley's own frame
    xs = np.linspace(-2.5, 2.5, 300); ys = np.linspace(-2.5, 2.5, 300)
    XX, YY = np.meshgrid(xs, ys)
    P = np.stack([XX, YY], -1)
    F = 0.5 * np.einsum("...i,ij,...j->...", P, H, P)
    ax.contour(XX, YY, F, levels=np.array([0.05, 0.25, 0.8, 2.0, 4.0]), colors="#c9cdd6", linewidths=0.6)
    a, g = adam(H, x0), gd(H, x0)
    ax.plot(a[:, 0], a[:, 1], "-", color=lm.ACCENT, lw=1.2)
    ax.plot(a[:, 0], a[:, 1], "o", color=lm.ACCENT, ms=1.8)
    ax.plot(g[:, 0], g[:, 1], "-", color=lm.GRAY, lw=0.8, alpha=0.9, zorder=3)
    ax.plot(g[:, 0], g[:, 1], "o", color=lm.GRAY, ms=1.4, zorder=3)
    # where each method is after the last step
    ax.plot(*g[-1], "s", color=lm.GRAY, ms=4.5, mec="white", mew=0.6, zorder=4)
    ax.plot(*a[-1], "D", color=lm.ACCENT, ms=4.5, mec="white", mew=0.6, zorder=4)
    ax.plot(*x0, "o", color=lm.INK, ms=4, mfc="white", mew=1)
    ax.plot(0, 0, "*", color=lm.CORAL, ms=7)
    fa = 0.5 * a[-1] @ H @ a[-1]; fg = 0.5 * g[-1] @ H @ g[-1]
    curves[ang] = (np.einsum("ki,ij,kj->k", a, H, a) / 2, np.einsum("ki,ij,kj->k", g, H, g) / 2)
    print(title, "f after %d steps" % K + ": adam %.2e  gd %.2e" % (fa, fg),
          " adam f at 20,40:", [0.5 * a[j] @ H @ a[j] for j in (20, 40)])
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left")
    ax.set_xlabel("$\\theta_1$"); ax.set_ylabel("$\\theta_2$")
b = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
axes[0].text(-2.4, 1.0, "Adam: straight\ndown the valley", color=lm.ACCENT, fontsize=7.5, bbox=b)
axes[0].text(-2.4, -1.6, "gradient descent:\nslower", color="#5f646c", fontsize=7.5, bbox=b)
axes[1].text(-2.4, 2.3, "Adam: loses\nits advantage", color=lm.ACCENT, fontsize=7.5, bbox=b, va="top")
c = axes[2]
kk = np.arange(K + 1)
c.semilogy(kk, curves[0.0][1], color=lm.GRAY, lw=1.3)
c.semilogy(kk, curves[0.0][0], color=lm.ACCENT, lw=1.6)
c.semilogy(kk, curves[np.pi / 4][0], color=lm.ACCENT, lw=1.4, ls=(0, (3, 1.5)))
c.set_xlim(0, K); c.set_ylim(1e-2, 12)
c.set_xlabel("step"); c.set_ylabel("loss $f(\\boldsymbol{\\theta})$")
c.set_title("(c) loss", loc="left")
c.text(31, 0.75, "gradient descent", color="#5f646c", fontsize=7.5)
c.text(25, 3.0, "Adam, rotated", color=lm.ACCENT, fontsize=7.5)
c.text(3, 0.025, "Adam, along the axes", color=lm.ACCENT, fontsize=7.5)
lm.save(fig, __file__, "ch06_rotate")
