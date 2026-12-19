"""Chapter 1: one-hot vectors (every word equally far from every other) vs. a
hand-made 2-D toy embedding in which directions carry meaning.
The toy coordinates are invented for illustration; they are NOT a trained model."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")

TOY = {"man": (1.0, 1.0), "woman": (1.3, 2.7), "king": (4.1, 1.3), "queen": (4.3, 3.1),
       "boy": (0.2, 0.3), "girl": (0.4, 2.0), "prince": (3.3, 0.6), "princess": (3.5, 2.4)}


def arrow(ax, s, e, color, lw=1.6, ls="-", alpha=1.0):
    ax.annotate("", xy=e, xytext=s, arrowprops=dict(
        arrowstyle="-|>,head_length=0.5,head_width=0.25", color=color, lw=lw, ls=ls,
        alpha=alpha, shrinkA=4, shrinkB=4))


def main():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    # ---- (a) one-hot in 3-D
    ax = fig.add_axes([-0.03, -0.04, 0.42, 1.0], projection="3d")
    E = np.eye(3)
    names = ["cat", "dog", "car"]
    cols = [lm.CORAL, lm.GREEN, lm.PURPLE]
    for i in range(3):
        ax.quiver(0, 0, 0, *E[i], color=cols[i], lw=2.0, arrow_length_ratio=0.13)
        ax.text(*(E[i] * 1.18 + np.array([0, 0.0, -0.02 if i == 2 else 0.0]) + (np.array([0.0, 0.12, 0.0]) if i == 2 else 0)), names[i], color=cols[i], fontsize=9,
                ha="center", fontweight="bold")
    for i in range(3):
        for j in range(i + 1, 3):
            ax.plot(*np.c_[E[i], E[j]], color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
    mid = (E[0] + E[1]) / 2
    ax.text(mid[0] + 0.05, mid[1] + 0.05, mid[2] - 0.02, r"$\sqrt{2}$", fontsize=8.5, color=lm.GRAY)
    mid = (E[1] + E[2]) / 2
    ax.text(mid[0], mid[1] + 0.08, mid[2] + 0.02, r"$\sqrt{2}$", fontsize=8.5, color=lm.GRAY)
    mid = (E[0] + E[2]) / 2
    ax.text(mid[0] + 0.06, mid[1], mid[2] + 0.02, r"$\sqrt{2}$", fontsize=8.5, color=lm.GRAY)
    ax.set_xlim(0, 1.1); ax.set_ylim(0, 1.1); ax.set_zlim(0, 1.1)
    ax.view_init(elev=22, azim=35)
    ax.set_box_aspect((1, 1, 1), zoom=0.9)
    ax.set_axis_off()
    fig.text(0.0, 0.97, "(a) one-hot: all words equally far apart", fontsize=8.5, va="top")
    # ---- (b) toy embedding
    ax = fig.add_axes([0.47, 0.06, 0.52, 0.80])
    for w, (x, y) in TOY.items():
        royal = w in ("king", "queen", "prince", "princess")
        ax.scatter(x, y, s=22, color=lm.ACCENT if royal else lm.BLUE, zorder=5)
        dx, ha = (-0.12, "right") if w in ("man", "woman", "boy", "girl", "princess") else ((0.22 if w == "queen" else 0.12), "left")
        ax.text(x + dx, y, w, fontsize=8.5, ha=ha, va="center", color=lm.INK)
    P = {k: np.array(v) for k, v in TOY.items()}
    # "female" offsets
    for a, b in [("man", "woman"), ("king", "queen")]:
        arrow(ax, P[a], P[b], lm.CORAL, lw=1.7)
    for a, b in [("boy", "girl"), ("prince", "princess")]:
        arrow(ax, P[a], P[b], lm.CORAL, lw=1.0, alpha=0.45)
    # "royal" offsets
    for a, b in [("man", "king"), ("woman", "queen")]:
        arrow(ax, P[a], P[b], lm.GOLD, lw=1.7)
    target = P["king"] - P["man"] + P["woman"]
    ax.scatter(*target, s=70, facecolor="none", edgecolor=lm.ACCENT, lw=1.1, ls=(0, (2, 1.5)), zorder=6)
    lm.annotate(ax, r"$\mathbf{king}-\mathbf{man}+\mathbf{woman}$", xy=target + np.array([0.08, 0.1]),
                xytext=(1.55, 3.75), color=lm.ACCENT)
    ax.text(2.6, 1.32, "royal", color=lm.WARN, fontsize=8, ha="center", rotation=6)
    ax.text(1.3, 1.85, "female", color=lm.CORAL, fontsize=8, ha="left", rotation=80)
    ax.set_xlim(-0.6, 5.3); ax.set_ylim(-0.1, 4.1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal")
    fig.text(0.47, 0.97, "(b) a toy embedding: directions carry meaning", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch01_embeddings")
    # numbers quoted in the text
    for w in ["queen", "princess", "king", "woman"]:
        print(w, np.round(np.linalg.norm(target - P[w]), 3))
    print("target", target)


if __name__ == "__main__":
    main()
