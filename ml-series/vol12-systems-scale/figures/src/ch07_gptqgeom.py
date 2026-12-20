"""Chapter 7, Section 6: why rounding each weight to its nearest level is not
the best you can do.

Two weights w = (0.45, 0.35) (in units of the quantisation step) feed on two
inputs with correlation 0.9, so the output error of a choice w_hat is
E = (w_hat - w) H (w_hat - w)^T with H = [[1, 0.9], [0.9, 1]].
Grid points: the values int quantisation allows. Contours: E.
Round-to-nearest picks (0, 0); GPTQ rounds w1, shifts w2 by the optimal
compensation -rho * (error in w1), then rounds w2.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
BB = dict(fc="white", ec="none", alpha=0.85, pad=0.8)
rho = 0.9
H = np.array([[1, rho], [rho, 1]])
w = np.array([0.45, 0.35])


def E(p):
    e = np.asarray(p) - w
    return e @ H @ e


fig, ax = lm.figure("text", aspect=0.8)
x = np.linspace(-1.3, 2.3, 400)
X, Y = np.meshgrid(x, x)
Z = H[0, 0] * (X - w[0]) ** 2 + 2 * H[0, 1] * (X - w[0]) * (Y - w[1]) + H[1, 1] * (Y - w[1]) ** 2
levels = [0.02, 0.0785, 0.2, 0.6085, 1.2, 2.0]
ax.contourf(X, Y, Z, levels=[0] + levels + [50], cmap=lm.cmap(), alpha=0.32)
ax.contour(X, Y, Z, levels=levels, colors=[lm.ACCENT], linewidths=0.5, alpha=0.6)
gx, gy = np.meshgrid(np.arange(-1, 3), np.arange(-1, 3))
ax.plot(gx.ravel(), gy.ravel(), "o", color=lm.INK, ms=3.5, zorder=3)
ax.plot(*w, "*", color=lm.BLUE, ms=11, zorder=6, mec="white", mew=0.5)
ax.text(w[0] + 0.1, w[1] + 0.02, "$\\mathbf{w}$ (exact)", color=lm.BLUE, fontsize=8.5, va="center")

# RTN
r = np.round(w)
ax.plot(*r, "o", color=lm.CORAL, ms=8, mfc="none", mew=1.6, zorder=5)
ax.annotate(f"round to nearest\n$E = {E(r):.2f}$", xy=r, xytext=(-1.2, -0.85), fontsize=8, bbox=BB,
            color=lm.CORAL, arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8))
# GPTQ path
q1 = np.round(w[0]); c = q1 - w[0]
mid = np.array([q1, w[1] - rho * c])
g = np.array([q1, np.round(mid[1])])
ax.annotate("", xy=mid, xytext=w, arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=1.5))
ax.annotate("", xy=g, xytext=mid, arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=1.5,
                                                   ls=(0, (2, 1.5))))
ax.plot(*g, "o", color=lm.GREEN, ms=8, mfc="none", mew=1.6, zorder=5)
ax.annotate("1. round $w_1$, and shift\n$w_2$ to compensate", xy=(0.22, 0.56), xytext=(-1.22, 0.45),
            fontsize=7.8, color=lm.GREEN, va="center", bbox=BB,
            arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=0.7))
ax.annotate(f"2. round $w_2$: GPTQ\n$E = {E(g):.3f}$", xy=g, xytext=(-1.22, 1.55), fontsize=8, bbox=BB,
            color=lm.GREEN, arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=0.8))
# best
cands = [(a, b) for a in range(-1, 3) for b in range(-1, 3)]
best = min(cands, key=E)
ax.plot(*best, "s", color=lm.PURPLE, ms=9, mfc="none", mew=1.4, zorder=5)
ax.annotate(f"best grid point\n$E = {E(best):.3f}$", xy=best, xytext=(1.3, -0.85),
            fontsize=8, bbox=BB, color=lm.PURPLE,
            arrowprops=dict(arrowstyle="-|>", color=lm.PURPLE, lw=0.8))
# cheap direction
ax.annotate("", xy=(2.15, 0.75), xytext=(1.45, 1.45),
            arrowprops=dict(arrowstyle="<|-|>", color=lm.INK, lw=0.8))
ax.text(1.85, 1.25, "cheap\ndirection", fontsize=7.5, color=lm.INK)
ax.set_xlim(-1.3, 2.3); ax.set_ylim(-1.15, 2.3)
ax.set_aspect("equal")
ax.set_xticks(range(-1, 3)); ax.set_yticks(range(-1, 3))
ax.set_xlabel("$\\hat w_1$ (quantisation steps)")
ax.set_ylabel("$\\hat w_2$ (quantisation steps)")
print("RTN", E(r), "mid", mid, "GPTQ", g, E(g), "best", best, E(best))
lm.save(fig, __file__, "ch07_gptqgeom")
