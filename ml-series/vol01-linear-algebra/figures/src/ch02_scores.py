"""Chapter 2: a linear score w.x as a toy spam filter.
Level sets of w.x are lines perpendicular to w; the decision boundary w.x = 0 is the
set of vectors orthogonal to w; an email's score divided by |w| is its distance to
the boundary. The handful of emails is made up (synthetic)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="1A5276")


def arrow(ax, start, end, color, lw=2.0, z=5, head=0.5):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={head},head_width={head*0.5}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


def main():
    w = np.array([1.0, -0.8])
    fig, ax = lm.figure("text", aspect=0.78)
    g = np.linspace(-0.3, 6.6, 300)
    X1, X2 = np.meshgrid(g, g)
    S = w[0] * X1 + w[1] * X2
    cm = LinearSegmentedColormap.from_list("ham_spam", [lm.BLUE, "#FFFFFF", lm.CORAL])
    ax.contourf(X1, X2, S, levels=np.linspace(-6, 6, 25), cmap=cm, alpha=0.32, zorder=0, extend="both")
    cs = ax.contour(X1, X2, S, levels=[-4, -3, -2, -1, 1, 2, 3, 4, 5], colors="#999999",
                    linewidths=0.5, zorder=1)
    ax.clabel(cs, fmt=lambda v: f"{v:+.0f}", fontsize=6.5, inline_spacing=2)
    ax.contour(X1, X2, S, levels=[0], colors=[lm.INK], linewidths=1.6, zorder=2)

    spam = np.array([[4, 1], [5, 1], [3, 0], [6, 2], [5, 3], [4, 2]])
    ham = np.array([[0, 2], [1, 3], [1, 4], [2, 5], [0, 1], [3, 5]])
    ax.scatter(*spam.T, s=26, color=lm.CORAL, edgecolor="white", lw=0.6, zorder=6)
    ax.scatter(*ham.T, s=26, color=lm.BLUE, edgecolor="white", lw=0.6, zorder=6, marker="s")
    for p in spam:
        assert w @ p > 0
    for p in ham:
        assert w @ p < 0

    # w drawn from a point on the boundary, with a right-angle mark
    base = np.array([2.4, 3.0])
    assert abs(w @ base) < 1e-12
    arrow(ax, base, base + 1.25 * w, lm.INK, lw=1.8)
    t = np.array([0.8, 1.0]) / np.linalg.norm([0.8, 1.0]); n = w / np.linalg.norm(w)
    s = 0.2
    pts = np.array([base + s * t, base + s * t + s * n, base + s * n])
    ax.plot(pts[:, 0], pts[:, 1], color=lm.INK, lw=0.7, zorder=5)
    ax.text(base[0] + 1.25 * w[0] + 0.12, base[1] + 1.25 * w[1] + 0.22, r"$\mathbf{w}$", fontsize=11,
            ha="left", va="center")

    # distance from one email to the boundary
    x = np.array([4.0, 1.0]); sx = w @ x
    foot = x - sx / (w @ w) * w
    ax.plot([x[0], foot[0]], [x[1], foot[1]], color=lm.INK, lw=0.9, ls=(0, (3, 2)), zorder=4)
    dist = sx / np.linalg.norm(w)
    mid = (x + foot) / 2
    ang = np.degrees(np.arctan2(foot[1] - x[1], foot[0] - x[0])) + 180
    ax.text(mid[0] - 0.08, mid[1] - 0.1, rf"${sx:.1f}/\|\mathbf{{w}}\|\approx{dist:.2f}$", rotation=ang,
            rotation_mode="anchor", ha="center", va="top", fontsize=7.5)
    ax.text(x[0] + 0.15, x[1] - 0.12, rf"$\mathbf{{w}}\cdot\mathbf{{x}}={sx:.1f}$", fontsize=7.5,
            ha="left", va="top")
    print("email", x, "score", sx, "dist", dist, "foot", foot)

    ax.text(1.05, 5.95, "not spam\n" r"($\mathbf{w}\cdot\mathbf{x}<0$)", color=lm.BLUE, fontsize=8.5,
            ha="center", va="top")
    ax.text(5.7, 5.0, "spam\n" r"($\mathbf{w}\cdot\mathbf{x}>0$)", color=lm.CORAL, fontsize=8.5,
            ha="center", va="top")
    ax.text(4.75, 5.55, r"boundary $\mathbf{w}\cdot\mathbf{x}=0$", rotation=np.degrees(np.arctan(1.25)) - 3,
            fontsize=8, ha="center", va="top", rotation_mode="anchor")
    ax.set_xlim(-0.3, 6.6); ax.set_ylim(-0.3, 6.3)
    ax.set_aspect("equal")
    ax.set_xlabel("times the word \u201cfree\u201d appears, $x_1$")
    ax.set_ylabel("times \u201cmeeting\u201d appears, $x_2$")
    ax.set_xticks(range(7)); ax.set_yticks(range(7))
    lm.save(fig, __file__, "ch02_spam_score")


if __name__ == "__main__":
    main()
