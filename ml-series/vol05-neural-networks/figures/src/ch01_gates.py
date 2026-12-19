"""Chapter 1: logic gates as threshold units (AND, OR, NAND, XOR?) and the
hand-wired two-layer XOR network seen in input space and hidden space.
All points are the four corners of the unit square; no data is synthetic."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
LIM = (-0.35, 1.45)


def point(ax, x, y, fires, size=70, z=5):
    if fires:
        ax.scatter([x], [y], s=size, color=lm.ACCENT, edgecolor="white", lw=0.8, zorder=z)
    else:
        ax.scatter([x], [y], s=size * 0.85, marker="s", facecolor="white",
                   edgecolor=lm.CORAL, lw=1.4, zorder=z)


def square_axes(ax, xl=r"$x_1$", yl=r"$x_2$"):
    ax.set_xlim(*LIM); ax.set_ylim(*LIM); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel(xl, labelpad=1); ax.set_ylabel(yl, labelpad=1, rotation=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#aaaaaa")


def halfplane(ax, w1, w2, b, color=lm.ACCENT, alpha=0.10, line=True, ls="-", lw=1.4):
    g = np.linspace(LIM[0], LIM[1], 400)
    XX, YY = np.meshgrid(g, g)
    Z = w1 * XX + w2 * YY + b
    ax.contourf(XX, YY, Z, levels=[0, 1e9], colors=[color], alpha=alpha)
    if line:
        ax.contour(XX, YY, Z, levels=[0], colors=[color], linewidths=lw, linestyles=ls)


def fig_gates():
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.05))
    gates = [("(a) AND", (1, 1, -1.5), lambda a, b: a and b, r"$x_1 + x_2 - 1.5 \geq 0$"),
             ("(b) OR", (1, 1, -0.5), lambda a, b: a or b, r"$x_1 + x_2 - 0.5 \geq 0$"),
             ("(c) NAND", (-1, -1, 1.5), lambda a, b: not (a and b), r"$-x_1 - x_2 + 1.5 \geq 0$")]
    for ax, (title, (w1, w2, b), f, rule) in zip(axes, gates):
        square_axes(ax)
        halfplane(ax, w1, w2, b)
        for x, y in CORNERS:
            point(ax, x, y, f(int(x), int(y)))
        ax.set_title(title, loc="left", fontsize=9)
        ax.text(0.5, -0.50, rule, fontsize=7.8, ha="center", va="top",
                transform=ax.transAxes, color=lm.INK)
    ax = axes[3]
    square_axes(ax)
    for x, y in CORNERS:
        point(ax, x, y, int(x) != int(y))
    ax.set_title("(d) XOR", loc="left", fontsize=9)
    ax.text(0.5, 0.5, "?", fontsize=22, ha="center", va="center", color=lm.GRAY)
    ax.text(0.5, -0.50, "no single line works", fontsize=7.8, ha="center",
            va="top", color=lm.CORAL, transform=ax.transAxes)
    fig.subplots_adjust(wspace=0.55, bottom=0.34)
    lm.save(fig, __file__, "ch01_gates")


def step(a):
    return (a >= 0).astype(float)


def fig_xor_solved():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35))
    # (a) input space: OR and NAND half-planes; their overlap is the XOR region
    square_axes(a1)
    g = np.linspace(LIM[0], LIM[1], 400)
    XX, YY = np.meshgrid(g, g)
    both = ((XX + YY - 0.5) >= 0) & ((-XX - YY + 1.5) >= 0)
    a1.contourf(XX, YY, both.astype(float), levels=[0.5, 2], colors=[lm.ACCENT], alpha=0.12)
    a1.contour(XX, YY, XX + YY - 0.5, levels=[0], colors=[lm.GREEN], linewidths=1.3)
    a1.contour(XX, YY, -XX - YY + 1.5, levels=[0], colors=[lm.PURPLE], linewidths=1.3)
    a1.text(-0.32, -0.27, r"$h_1$: OR", color=lm.GREEN, fontsize=8, ha="left", va="center")
    a1.text(1.45, 1.33, r"$h_2$: NAND", color=lm.PURPLE, fontsize=8, ha="right", va="center")
    for x, y in CORNERS:
        point(a1, x, y, int(x) != int(y))
    names = {(0, 0): "A", (0, 1): "B", (1, 0): "C", (1, 1): "D"}
    for (x, y), n in names.items():
        a1.text(x - 0.13, y + 0.10, n, fontsize=8, color=lm.GRAY, ha="center")
    a1.set_title("(a) input space", loc="left", fontsize=9)
    # (b) hidden space
    square_axes(a2, xl=r"$h_1$", yl=r"$h_2$")
    H = np.c_[step(CORNERS @ [1, 1] - 0.5), step(CORNERS @ [-1, -1] + 1.5)]
    halfplane(a2, 1, 1, -1.5)
    point(a2, 0, 1, False); point(a2, 1, 0, False); point(a2, 1, 1, True, size=110)
    a2.text(0.0 + 0.12, 1.0 + 0.10, "A", fontsize=8, color=lm.GRAY)
    a2.text(1.0 + 0.10, 0.0 + 0.08, "D", fontsize=8, color=lm.GRAY)
    a2.text(1.0 + 0.10, 1.0 + 0.10, "B, C", fontsize=8, color=lm.GRAY)
    a2.text(0.62, -0.05, "empty", fontsize=7.5, color=lm.GRAY, ha="center", va="center")
    a2.scatter([0], [0], s=40, facecolor="none", edgecolor="#cccccc", lw=0.8, ls=(0, (2, 2)))
    a2.text(1.12, 0.55, "output:\nAND", fontsize=8, color=lm.ACCENT, ha="left", va="center")
    a2.set_title("(b) hidden space", loc="left", fontsize=9)
    fig.subplots_adjust(wspace=0.45)
    lm.save(fig, __file__, "ch01_xor_solved")


fig_gates()
fig_xor_solved()
