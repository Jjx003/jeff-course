"""Chapter 2: three ways to measure length, and their balls.
 - ch02_three_norms: taxicab (L1), straight line (L2), chess king (L-infinity) routes
                     from O to P=(3,2), each with the ball of all points at that same
                     distance from O
 - ch02_unit_balls:  (a) nested unit 'balls' |x|_p = 1 for several p,
                     (b) the nearest neighbour of a query changes with the norm"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")


def arrow(ax, start, end, color, lw=1.6, z=5, head=0.45, ls="-"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={head},head_width={head*0.5}",
                                color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=z)


def pnorm_curve(p, r=1.0, n=2000):
    """Points with |x|_p = r, traced by angle."""
    t = np.linspace(0, 2 * np.pi, n)
    c, s = np.cos(t), np.sin(t)
    if np.isinf(p):
        k = np.maximum(np.abs(c), np.abs(s))
    else:
        k = (np.abs(c) ** p + np.abs(s) ** p) ** (1 / p)
    return r * c / k, r * s / k


def grid(ax, L):
    for k in range(-L, L + 1):
        ax.plot([k, k], [-L, L], color="#EEEEEE", lw=0.5, zorder=0)
        ax.plot([-L, L], [k, k], color="#EEEEEE", lw=0.5, zorder=0)
    ax.plot([-L, L], [0, 0], color="#BBBBBB", lw=0.6, zorder=0)
    ax.plot([0, 0], [-L, L], color="#BBBBBB", lw=0.6, zorder=0)
    ax.set_xlim(-L - 0.3, L + 0.3); ax.set_ylim(-L - 0.3, L + 0.3)
    ax.set_aspect("equal"); ax.axis("off")


def fig_three_norms():
    P = np.array([3, 2])
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.6))
    specs = [(1, lm.CORAL, "(a) $L^1$: the taxicab", r"$\|\mathbf{p}\|_1=3+2=5$"),
             (2, lm.ACCENT, "(b) $L^2$: as the crow flies", r"$\|\mathbf{p}\|_2=\sqrt{3^2+2^2}\approx3.61$"),
             (np.inf, lm.GREEN, r"(c) $L^\infty$: the chess king", r"$\|\mathbf{p}\|_\infty=\max(3,2)=3$")]
    for ax, (p, col, title, lab) in zip(axes, specs):
        grid(ax, 5)
        r = np.abs(P).sum() if p == 1 else (np.linalg.norm(P) if p == 2 else np.abs(P).max())
        x, y = pnorm_curve(p, r)
        ax.fill(x, y, color=col, alpha=0.08, lw=0, zorder=1)
        ax.plot(x, y, color=col, lw=1.2, zorder=2)
        if p == 1:
            arrow(ax, (0, 0), (3, 0), col, lw=1.4, head=0.35); arrow(ax, (3, 0), (3, 2), col, lw=1.4, head=0.35)
            path = np.array([[0, 0], [0, 1], [1, 1], [1, 2], [2, 2], [3, 2]])
            ax.plot(*path.T, color=col, lw=1.2, ls=(0, (2, 1.5)), zorder=3)
            ax.text(-4.9, -5.6, "every grid route that never\nbacktracks has length 5", fontsize=7,
                    color=lm.GRAY, va="top")
        elif p == 2:
            arrow(ax, (0, 0), P, col, lw=1.8)
            ax.text(-4.9, -5.6, "the straight line,\nfrom Pythagoras", fontsize=7, color=lm.GRAY, va="top")
        else:
            path = np.array([[0, 0], [1, 1], [2, 2], [3, 2]])
            for a, b in zip(path[:-1], path[1:]):
                arrow(ax, a, b, col, lw=1.4, head=0.35)
            for i, (pa, pb) in enumerate(zip(path[:-1], path[1:]), start=1):
                m = (pa + pb) / 2
                off = np.array([-0.35, 0.3]) if i < 3 else np.array([0.0, -0.45])
                ax.text(*(m + off), str(i), fontsize=7, color=col, ha="center", va="center")
            ax.text(-4.9, -5.6, "a king needs 3 moves:\ndiagonal steps are free", fontsize=7,
                    color=lm.GRAY, va="top")
        ax.scatter([0], [0], s=14, color=lm.INK, zorder=6)
        ax.scatter(*P, s=22, color=lm.INK, zorder=6)
        ax.text(P[0] - 0.2, P[1] + 0.45, r"$\mathbf{p}=(3,2)$", fontsize=8, ha="center",
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
        ax.text(0, 6.3, title, fontsize=8.5, ha="center", va="bottom")
        ax.text(0, 5.55, lab, fontsize=8, ha="center", va="bottom", color=col)
    plt.subplots_adjust(wspace=0.06, left=0.0, right=1.0, bottom=0.1, top=0.85)
    lm.save(fig, __file__, "ch02_three_norms")


def fig_unit_balls():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.4))
    ax = axes[0]
    ps = [0.5, 1, 1.5, 2, 4, np.inf]
    cols = [lm.GRAY, lm.CORAL, lm.GOLD, lm.ACCENT, lm.PURPLE, lm.GREEN]
    ax.plot([-1.25, 1.25], [0, 0], color="#CCCCCC", lw=0.6); ax.plot([0, 0], [-1.25, 1.25], color="#CCCCCC", lw=0.6)
    for p, c in zip(ps, cols):
        x, y = pnorm_curve(p)
        faint = p in (1.5, 4)
        ax.plot(x, y, color=c if not faint else "#B5B9BF", lw=0.7 if faint else (1.0 if p == 0.5 else 1.4),
                ls=(0, (3, 2)) if p == 0.5 else "-", zorder=1 if faint else 2)
    # direct labels where each labelled curve crosses the diagonal
    for p, c in zip(ps, cols):
        if p in (1.5, 4):
            continue
        k = 2 ** -0.5 if np.isinf(p) else 2 ** (1 / p) * 2 ** -0.5
        r = 1 / k
        px, py = r * np.cos(np.pi / 4), r * np.sin(np.pi / 4)
        lab = r"$p=\infty$" if np.isinf(p) else (r"$p=\frac{1}{2}$" if p == 0.5 else f"$p={p:g}$")
        ax.text(px + 0.05, py + 0.02, lab, fontsize=7.5, color=c, ha="left", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85), zorder=5)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-1.3, 1.45, r"(a) the unit balls $\|\mathbf{x}\|_p\leq 1$", fontsize=8.5, va="bottom")

    ax = axes[1]
    a = np.array([3.0, 0.0]); b = np.array([2.0, 2.0])
    print("a norms", np.abs(a).sum(), np.linalg.norm(a), np.abs(a).max())
    print("b norms", np.abs(b).sum(), np.linalg.norm(b), np.abs(b).max())
    for p, c in [(1, lm.CORAL), (2, lm.ACCENT), (np.inf, lm.GREEN)]:
        x, y = pnorm_curve(p, 3.0)
        ax.plot(x, y, color=c, lw=1.2)
    ax.plot([-3.4, 3.4], [0, 0], color="#CCCCCC", lw=0.6); ax.plot([0, 0], [-3.4, 3.4], color="#CCCCCC", lw=0.6)
    ax.scatter([0], [0], s=30, color=lm.INK, marker="*", zorder=6)
    ax.text(-0.15, -0.2, r"$\mathbf{q}$", fontsize=9, ha="right", va="top")
    ax.scatter(*a, s=22, color=lm.INK, zorder=6); ax.scatter(*b, s=22, color=lm.INK, zorder=6)
    ax.text(a[0] + 0.15, a[1] + 0.15, r"$\mathbf{a}$", fontsize=9, ha="left", va="bottom")
    ax.text(b[0] + 0.15, b[1] + 0.12, r"$\mathbf{b}$", fontsize=9, ha="left", va="bottom")
    ax.text(-2.4, 2.95, r"$L^\infty$", color=lm.GREEN, fontsize=8, ha="center", va="bottom")
    ax.text(-2.3, 1.9, r"$L^2$", color=lm.ACCENT, fontsize=8, ha="center")
    ax.text(-1.15, 1.1, r"$L^1$", color=lm.CORAL, fontsize=8, ha="center")
    ax.set_xlim(-3.4, 3.9); ax.set_ylim(-3.4, 3.6); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-3.4, 3.85, r"(b) balls of radius 3 around $\mathbf{q}$", fontsize=8.5, va="bottom")
    plt.subplots_adjust(wspace=0.1, left=0.0, right=1.0, bottom=0.0, top=0.88)
    lm.save(fig, __file__, "ch02_unit_balls")


if __name__ == "__main__":
    fig_three_norms()
    fig_unit_balls()
