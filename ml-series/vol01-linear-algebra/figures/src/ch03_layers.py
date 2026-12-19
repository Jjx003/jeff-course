"""Chapter 3: a two-layer network acting on the plane, with and without ReLU.

Produces ch03_relu_fold.pdf. Top row: x -> W1 x + b1 -> ReLU -> W2 h + b2.
Bottom row: the same two affine maps with the ReLU removed. All panels are
computed from the stated weights.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

lm.setup(accent="1A5276")
FAINT = "#E3E6EA"

W1 = np.array([[1.0, -0.5], [0.5, 1.0]]); b1 = np.array([0.4, -0.3])
W2 = np.array([[1.0, 0.6], [-0.7, 1.0]]); b2 = np.array([-0.6, -0.2])
F_SHAPE = 1.1 * np.array([[0.25, 0.2], [0.55, 0.2], [0.55, 0.8], [1.05, 0.8],
                          [1.05, 1.08], [0.55, 1.08], [0.55, 1.42], [1.2, 1.42],
                          [1.2, 1.7], [0.25, 1.7]]) - np.array([0.45, 0.75])

relu = lambda Z: np.maximum(Z, 0.0)
aff1 = lambda X: X @ W1.T + b1
aff2 = lambda X: X @ W2.T + b2


def densify(poly, k=40):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        t = np.linspace(0, 1, k, endpoint=False)[:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def grid(n=2, samples=200):
    t = np.linspace(-n, n, samples)
    lines = []
    for i, k in enumerate(np.arange(-n, n + 0.01, 0.5)):
        lines.append(("v", k, np.column_stack([np.full_like(t, k), t])))
        lines.append(("h", k, np.column_stack([t, np.full_like(t, k)])))
    return lines


def draw(ax, f, title, lim=(-2.6, 2.6, -2.6, 2.6), show_axes=True):
    for x in np.arange(-3, 3.01, 1):
        ax.axvline(x, color=FAINT, lw=0.5, zorder=0)
        ax.axhline(x, color=FAINT, lw=0.5, zorder=0)
    if show_axes:
        ax.axhline(0, color="#B5BBC2", lw=0.8, zorder=0)
        ax.axvline(0, color="#B5BBC2", lw=0.8, zorder=0)
    for kind, k, pts in grid():
        q = f(pts)
        ax.plot(q[:, 0], q[:, 1], color=lm.BLUE if kind == "v" else lm.CORAL,
                lw=0.6, alpha=0.75, zorder=2)
    Fq = f(densify(F_SHAPE))
    ax.add_patch(Polygon(Fq, closed=True, fc=lm.GOLD, ec="#A97A10", lw=0.7, alpha=0.9, zorder=4))
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal"); ax.set_axis_off()
    ax.set_title(title, fontsize=8.2, pad=2)


def main():
    fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 3.55))
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.87, wspace=0.12, hspace=0.36)
    ident = lambda X: X
    draw(axes[0, 0], ident, r"input $\mathbf{x}$")
    draw(axes[0, 1], aff1, r"$\mathbf{W}_1\mathbf{x}+\mathbf{b}_1$")
    draw(axes[0, 2], lambda X: relu(aff1(X)), r"ReLU: negatives $\to 0$")
    draw(axes[0, 3], lambda X: aff2(relu(aff1(X))), r"$\mathbf{W}_2\mathbf{h}+\mathbf{b}_2$")
    draw(axes[1, 0], ident, r"input $\mathbf{x}$")
    draw(axes[1, 1], aff1, r"$\mathbf{W}_1\mathbf{x}+\mathbf{b}_1$")
    draw(axes[1, 3], lambda X: aff2(aff1(X)), r"$\mathbf{W}_2\mathbf{h}+\mathbf{b}_2$")
    ax = axes[1, 2]; ax.set_axis_off()
    ax.text(0.5, 0.5, "(no ReLU)", ha="center", va="center", fontsize=8.5, color=lm.GRAY,
            transform=ax.transAxes)
    for r in range(2):
        for c in range(3):
            axes[r, c].annotate("", xy=(1.1, 0.5), xytext=(0.98, 0.5), xycoords="axes fraction",
                                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9))
    fig.text(0.0, 0.995, "with a ReLU between the layers: the sheet is folded",
             fontsize=8.8, color=lm.ACCENT, fontweight="bold", va="top")
    fig.text(0.0, 0.468, "without it: two linear layers make one straight, evenly spaced grid",
             fontsize=8.8, color=lm.ACCENT, fontweight="bold", va="top")
    lm.save(fig, __file__, "ch03_relu_fold")


if __name__ == "__main__":
    main()
