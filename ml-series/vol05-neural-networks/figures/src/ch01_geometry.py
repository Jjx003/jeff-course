"""Chapter 1: geometry of a perceptron.  (a) the weight vector is normal to
the decision boundary; w.x + b measures signed distance.  (b) one perceptron
update w <- w + x on a misclassified positive point (boundary through the
origin, i.e. bias folded into the vectors)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")


def arrow(ax, start, end, color, lw=1.6, ls="-", z=6):
    ax.annotate("", xy=end, xytext=start, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=11))


def shade(ax, w, b, lim, color=lm.ACCENT, alpha=0.09):
    g = np.linspace(-lim, lim, 400)
    XX, YY = np.meshgrid(g, g)
    Z = w[0] * XX + w[1] * YY + b
    ax.contourf(XX, YY, Z, levels=[0, 1e9], colors=[color], alpha=alpha)
    ax.contourf(XX, YY, Z, levels=[-1e9, 0], colors=[lm.CORAL], alpha=0.05)
    return XX, YY, Z


def clean(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.6, zorder=0)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.45))

# (a) w normal to the boundary, signed distance
lim = 3.0
w = np.array([1.0, 0.6]); b = -1.2
nw = np.linalg.norm(w)
clean(a1, lim)
XX, YY, Z = shade(a1, w, b, lim)
a1.contour(XX, YY, Z, levels=[0], colors=[lm.INK], linewidths=1.3)
foot = -b / nw**2 * w                     # closest boundary point to origin
arrow(a1, foot, foot + 1.25 * w / nw, lm.ACCENT, lw=1.8)
# right-angle marker where w meets the boundary
u_n, u_t = w / nw, np.array([-w[1], w[0]]) / nw
sq = 0.22
a1.plot(*np.array([foot + sq * u_t, foot + sq * (u_t + u_n), foot + sq * u_n]).T,
        color=lm.ACCENT, lw=0.8, zorder=6)
a1.text(*(foot + 1.25 * w / nw + np.array([0.12, -0.32])), r"$\mathbf{w}$",
        color=lm.ACCENT, fontsize=10)
x = np.array([1.45, 2.3])
a1.scatter(*x, s=26, color=lm.INK, zorder=7)
a1.text(x[0] + 0.14, x[1] + 0.06, r"$\mathbf{x}$", fontsize=9.5, va="bottom")
dist = (w @ x + b) / nw
proj = x - dist * w / nw
a1.plot([x[0], proj[0]], [x[1], proj[1]], color=lm.GOLD, lw=1.4, ls=(0, (3, 1.5)), zorder=6)
a1.annotate("signed distance\n" r"$(\mathbf{w}\cdot\mathbf{x}+b)/\|\mathbf{w}\|$",
            xy=(x + proj) / 2, xytext=(-2.9, 0.35), color=lm.WARN, ha="left", va="center",
            fontsize=7.5,
            arrowprops=dict(arrowstyle="-|>", color=lm.WARN, lw=0.8, shrinkA=2, shrinkB=3,
                            connectionstyle="arc3,rad=-0.2"))
a1.text(2.85, -0.9, r"$\hat y=+1$", color=lm.ACCENT, fontsize=8.5, ha="right")
a1.text(-2.85, -1.7, r"$\hat y=-1$", color=lm.CORAL, fontsize=8.5, ha="left")
a1.text(2.45, -2.6, r"$\mathbf{w}\cdot\mathbf{x}+b=0$", fontsize=8, color=lm.INK,
        ha="right", va="center")
a1.set_title("(a) the weight vector is normal", loc="left", fontsize=9)

# (b) one update
lim = 2.6
w0 = np.array([1.6, -0.5])
xp = np.array([0.4, 1.7])                 # a positive point, currently on the wrong side
w1 = w0 + xp
clean(a2, lim)
g = np.linspace(-lim, lim, 400)
XX, YY = np.meshgrid(g, g)
a2.contourf(XX, YY, w1[0] * XX + w1[1] * YY, levels=[0, 1e9], colors=[lm.ACCENT], alpha=0.09)
a2.contour(XX, YY, w0[0] * XX + w0[1] * YY, levels=[0], colors=[lm.GRAY], linewidths=1.0,
           linestyles=[(0, (4, 2))])
a2.contour(XX, YY, w1[0] * XX + w1[1] * YY, levels=[0], colors=[lm.INK], linewidths=1.3)
arrow(a2, (0, 0), w0, lm.GRAY, lw=1.5)
arrow(a2, w0, w1, lm.GREEN, lw=1.2, ls=(0, (2, 1.5)))
arrow(a2, (0, 0), w1, lm.ACCENT, lw=1.9)
arrow(a2, (0, 0), xp, lm.GREEN, lw=1.2)
a2.scatter(*xp, s=40, color=lm.ACCENT, edgecolor="white", zorder=8)
a2.text(w0[0] + 0.08, w0[1] - 0.28, r"old $\mathbf{w}$", color=lm.GRAY, fontsize=8.5)
a2.text(w1[0] + 0.10, w1[1] + 0.05, r"new $\mathbf{w}+\mathbf{x}$", color=lm.ACCENT,
        fontsize=8.5, ha="left")
a2.text(xp[0] - 0.22, xp[1] + 0.12, r"$\mathbf{x}$ ($y=+1$)", color=lm.GREEN, fontsize=8.5,
        ha="right", va="bottom", zorder=9,
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))
a2.text(-2.5, -1.95, "old\nboundary", color=lm.GRAY, fontsize=7.5, ha="left", va="center")
a2.text(-2.55, 0.75, "new\nboundary", color=lm.INK, fontsize=7.5, ha="left", va="center")
a2.set_title("(b) one update", loc="left", fontsize=9)
fig.subplots_adjust(wspace=0.12)
print("x on old side:", w0 @ xp, " new:", w1 @ xp, " |x|^2:", xp @ xp)
lm.save(fig, __file__, "ch01_geometry")
