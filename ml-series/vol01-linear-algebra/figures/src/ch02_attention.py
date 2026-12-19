"""Chapter 2: attention as a soft nearest-neighbour lookup, in two dimensions.
(a) a query and four keys, with the dot-product scores; (b) softmax turns scores into
weights (and multiplying the scores by 4 makes the weights nearly one-hot);
(c) the output is the weighted average of the values. Toy numbers, computed here."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")

q = np.array([1.2, 0.8])
K = np.array([[1.6, 0.9], [0.3, 1.5], [-1.3, 0.4], [0.8, -1.2]])
V = np.array([[3.0, 1.0], [1.0, 3.0], [-2.0, 1.0], [1.0, -2.0]])
COLS = [lm.ACCENT, lm.GREEN, lm.PURPLE, lm.GOLD]


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def arrow(ax, start, end, color, lw=1.8, z=5, head=0.45):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={head},head_width={head*0.5}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


def main():
    s = K @ q
    s[np.abs(s) < 1e-12] = 0.0
    a = softmax(s); a4 = softmax(4 * s)
    o = a @ V; o4 = a4 @ V
    print("scores", s, "weights", a.round(3), "sharp", a4.round(3), "out", o, o4)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.3),
                             gridspec_kw=dict(width_ratios=[1, 1.05, 1]))
    # (a) query and keys
    ax = axes[0]
    ax.set_xlim(-1.7, 2.3); ax.set_ylim(-1.6, 1.95); ax.set_aspect("equal"); ax.axis("off")
    ax.plot([-1.6, 2.2], [0, 0], color="#E3E3E3", lw=0.6); ax.plot([0, 0], [-1.5, 1.9], color="#E3E3E3", lw=0.6)
    for i, (k, c) in enumerate(zip(K, COLS), start=1):
        arrow(ax, (0, 0), k, c, lw=1.5)
        off = {1: (0.08, 0.12), 2: (0.1, 0.1), 3: (-0.05, 0.12), 4: (0.12, -0.05)}[i]
        ha = "right" if i == 3 else "left"
        ax.text(k[0] + off[0], k[1] + off[1], rf"$\mathbf{{k}}_{i}$" "\n" rf"${s[i-1]:+.2f}$".replace("+0.00", "0"),
                color=c, fontsize=7.5, ha=ha, va="center", linespacing=1.1)
    arrow(ax, (0, 0), q, lm.CORAL, lw=2.6, z=6)
    ax.text(q[0] * 0.55 - 0.05, q[1] * 0.55 + 0.17, r"$\mathbf{q}$", color=lm.CORAL, fontsize=10, ha="right")
    fig.text(0.0, 0.99, r"(a) scores $\mathbf{q}\cdot\mathbf{k}_i$", fontsize=8.5, va="top")
    # (b) weights
    ax = axes[1]
    x = np.arange(4)
    ax.bar(x - 0.19, a, width=0.36, color=COLS, alpha=0.9, lw=0)
    ax.bar(x + 0.19, a4, width=0.36, color="white", edgecolor=COLS, lw=1.0, hatch="////")
    for xi, ai in zip(x, a):
        ax.text(xi - 0.19, ai + 0.02, f"{ai:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([rf"$\mathbf{{k}}_{i}$" for i in range(1, 5)])
    ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("weight", labelpad=1)
    ax.text(1.0, 0.82, "solid: softmax of scores\nhatched: scores $\\times4$", fontsize=7, color=lm.INK)
    fig.text(0.345, 0.99, "(b) softmax: weights sum to 1", fontsize=8.5, va="top")
    # (c) values and output
    ax = axes[2]
    ax.set_xlim(-2.6, 3.6); ax.set_ylim(-2.6, 3.6); ax.set_aspect("equal"); ax.axis("off")
    ax.fill(*V[[0, 1, 2, 3, 0]].T, color="#F2F2F2", lw=0, zorder=0)
    for i, (v, c, w) in enumerate(zip(V, COLS, a), start=1):
        ax.plot([o[0], v[0]], [o[1], v[1]], color=c, lw=0.4 + 6 * w, alpha=0.55, solid_capstyle="round", zorder=1)
        ax.scatter(*v, s=26, color=c, zorder=4)
        off = {1: (0.12, -0.35), 2: (0.15, 0.1), 3: (-0.15, 0.1), 4: (0.15, -0.05)}[i]
        ax.text(v[0] + off[0], v[1] + off[1], rf"$\mathbf{{v}}_{i}$", color=c, fontsize=8.5,
                ha="right" if i == 3 else "left", va="center")
    ax.scatter(*o, s=70, marker="*", color=lm.CORAL, zorder=6, edgecolor="white", lw=0.5)
    ax.scatter(*o4, s=40, marker="*", color="white", edgecolor=lm.CORAL, lw=0.8, zorder=6)
    lm.annotate(ax, "output", xy=(o[0] - 0.1, o[1] + 0.12), xytext=(0.2, 2.2), color=lm.CORAL)
    lm.annotate(ax, "sharper", xy=(o4[0] + 0.05, o4[1] - 0.12), xytext=(2.0, -1.4), color=lm.GRAY)
    fig.text(0.69, 0.99, r"(c) output $=a_1\mathbf{v}_1+\dots+a_4\mathbf{v}_4$", fontsize=8.5, va="top")
    plt.subplots_adjust(wspace=0.22, left=0.0, right=1.0, bottom=0.1, top=0.86)
    lm.save(fig, __file__, "ch02_attention")


if __name__ == "__main__":
    main()
