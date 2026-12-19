"""Chapter 2: distance versus angle for documents of different lengths.
Three toy documents described by word counts over a two-word vocabulary
(ball, vote): a short sports piece A, a long sports piece B, a short politics piece C."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

lm.setup(accent="1A5276")

A = np.array([3.0, 1.0]); B = np.array([12.0, 5.0]); C = np.array([1.0, 4.0])
COL = {"A": lm.ACCENT, "B": lm.GREEN, "C": lm.CORAL}


def axes_style(ax, lim):
    ax.set_xlim(-0.4, lim[0]); ax.set_ylim(-0.4, lim[1]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("count of \u201cball\u201d", fontsize=8, labelpad=2)
    ax.set_ylabel("count of \u201cvote\u201d", fontsize=8, labelpad=2)


def deg(v):
    return np.degrees(np.arctan2(v[1], v[0]))


def main():
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25),
                             gridspec_kw=dict(width_ratios=[1.35, 1.35, 1]))
    pts = {"A": A, "B": B, "C": C}
    # (a) distance
    ax = axes[0]; axes_style(ax, (13.4, 6.2))
    for k, p in pts.items():
        ax.scatter(*p, s=30, color=COL[k], zorder=5)
    ax.text(A[0] + 0.3, A[1] - 0.25, "A", color=COL["A"], fontsize=9, va="top")
    ax.text(B[0] - 0.3, B[1] + 0.1, "B", color=COL["B"], fontsize=9, ha="right")
    ax.text(C[0] - 0.3, C[1] + 0.1, "C", color=COL["C"], fontsize=9, ha="right")
    dAB, dAC = np.linalg.norm(A - B), np.linalg.norm(A - C)
    ax.plot(*np.c_[A, B], color=COL["B"], lw=1.1, ls=(0, (3, 2)))
    ax.plot(*np.c_[A, C], color=COL["C"], lw=1.1, ls=(0, (3, 2)))
    ax.text(7.3, 3.45, f"{dAB:.1f}", color=COL["B"], fontsize=8.5, ha="center", va="bottom")
    ax.text(2.4, 2.9, f"{dAC:.1f}", color=COL["C"], fontsize=8.5, ha="left")
    ax.text(0.02, 1.04, "(a) by distance, C is nearer to A", transform=ax.transAxes, fontsize=8.5)
    # (b) angle
    ax = axes[1]; axes_style(ax, (13.4, 6.2))
    for k, p in pts.items():
        far = p / np.linalg.norm(p) * 14
        ax.plot([0, far[0]], [0, far[1]], color=COL[k], lw=0.6, alpha=0.4, zorder=1)
        ax.annotate("", xy=p, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                    color=COL[k], lw=1.6, shrinkA=0, shrinkB=0), zorder=4)
    ax.text(A[0] + 0.3, A[1] - 0.25, "A", color=COL["A"], fontsize=9, va="top")
    ax.text(B[0] - 0.3, B[1] + 0.1, "B", color=COL["B"], fontsize=9, ha="right")
    ax.text(C[0] - 0.3, C[1] + 0.1, "C", color=COL["C"], fontsize=9, ha="right")
    aA, aB, aC = deg(A), deg(B), deg(C)
    ax.add_patch(Arc((0, 0), 2 * 7.2, 2 * 7.2, theta1=aA, theta2=aB, color=COL["B"], lw=1.2))
    ax.add_patch(Arc((0, 0), 2 * 2.2, 2 * 2.2, theta1=aA, theta2=aC, color=COL["C"], lw=1.2))
    ax.text(6.6, 3.35, f"{aB - aA:.0f}°", color=COL["B"], fontsize=8.5, ha="center")
    m = np.radians((aA + aC) / 2)
    ax.text(2.45 * np.cos(m) + 0.1, 2.45 * np.sin(m), f"{aC - aA:.0f}°", color=COL["C"], fontsize=8.5, ha="left")
    ax.text(0.02, 1.04, "(b) by angle, B is nearer to A", transform=ax.transAxes, fontsize=8.5)
    # (c) normalise first
    ax = axes[2]
    ax.set_xlim(-0.12, 1.18); ax.set_ylim(-0.12, 1.18); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.tick_params(labelsize=7)
    t = np.linspace(0, np.pi / 2, 100)
    ax.plot(np.cos(t), np.sin(t), color="#CCCCCC", lw=0.8)
    for k, p in pts.items():
        h = p / np.linalg.norm(p)
        ax.annotate("", xy=h, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                    color=COL[k], lw=1.4, shrinkA=0, shrinkB=0), zorder=4)
        ax.scatter(*h, s=16, color=COL[k], zorder=5)
    hA, hB, hC = (p / np.linalg.norm(p) for p in (A, B, C))
    ax.text(hA[0] + 0.05, hA[1] - 0.04, r"$\hat{\mathrm{A}}$", color=COL["A"], fontsize=9, va="top")
    ax.text(hB[0] + 0.06, hB[1] + 0.02, r"$\hat{\mathrm{B}}$", color=COL["B"], fontsize=9)
    ax.text(hC[0] + 0.05, hC[1] + 0.02, r"$\hat{\mathrm{C}}$", color=COL["C"], fontsize=9)
    ax.text(0.02, 1.04, "(c) normalised: both agree", transform=ax.transAxes, fontsize=8.5)
    print("dist A-B", dAB, "A-C", dAC, "angles", aB - aA, aC - aA,
          "unit dists", np.linalg.norm(hA - hB), np.linalg.norm(hA - hC))
    plt.subplots_adjust(wspace=0.18, left=0.03, right=0.995, bottom=0.12, top=0.88)
    lm.save(fig, __file__, "ch02_documents")


if __name__ == "__main__":
    main()
