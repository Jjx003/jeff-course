"""Chapter 7: rotary position embedding (RoPE) in one 2-D pair.

Uses the worked example of Section 7.1: theta = pi/6 per position,
q = (1, 1), k = (1, 0).  The query sits at position t, the key at s.
  ch07_rope.pdf  (a) t=1, s=2;  (b) t=4, s=5.  Both pairs are rotated by
                 different absolute amounts, but the angle between them, and
                 so their dot product, is the same (1.366).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc  # noqa: E402

theta = np.pi / 6
q = np.array([1.0, 1.0])
k = np.array([1.0, 0.0])


def R(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25),
                         gridspec_kw=dict(wspace=0.05))
for ax, (m, n), tag in zip(axes, [(1, 2), (4, 5)], "ab"):
    qr, kr = R(m * theta) @ q, R(n * theta) @ k
    score = qr @ kr
    print(f"t={m} s={n} q'={qr.round(3)} k'={kr.round(3)} score={score:.4f}")
    th = np.linspace(-0.2, np.pi + 0.2, 300)   # upper half: all vectors live there
    ax.plot(np.sqrt(2) * np.cos(th), np.sqrt(2) * np.sin(th), color="#EEEEEE", lw=0.8)
    ax.plot(np.cos(th), np.sin(th), color="#EEEEEE", lw=0.8)
    for v, col in [(q, lm.ACCENT), (k, lm.BLUE)]:
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col,
                    lw=1.0, ls=(0, (3, 2)), alpha=0.45, shrinkA=0, shrinkB=0))
    for v, col in [(qr, lm.ACCENT), (kr, lm.BLUE)]:
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col,
                    lw=2.0, shrinkA=0, shrinkB=0))
    # rotation arcs from original to rotated
    for v, ang, rad, col in [(q, m * theta, np.sqrt(2) + 0.12, lm.ACCENT),
                             (k, n * theta, 1.12, lm.BLUE)]:
        a0 = np.degrees(np.arctan2(v[1], v[0]))
        ax.add_patch(Arc((0, 0), 2 * rad, 2 * rad, theta1=a0, theta2=a0 + np.degrees(ang),
                         color=col, lw=0.8, alpha=0.6))
    # angle between rotated vectors
    aq, ak = np.degrees(np.arctan2(qr[1], qr[0])), np.degrees(np.arctan2(kr[1], kr[0]))
    lo, hi = sorted([aq, ak])
    ax.add_patch(Arc((0, 0), 0.62, 0.62, theta1=lo, theta2=hi, color=lm.WARN, lw=2.0, zorder=5))
    mid = np.radians((lo + hi) / 2)
    lab = mid + np.radians(48)
    ax.annotate("$15^\\circ$ apart", xy=(0.31 * np.cos(mid), 0.31 * np.sin(mid)),
                xytext=(0.78 * np.cos(lab), 0.78 * np.sin(lab)), fontsize=8,
                color=lm.WARN, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=lm.WARN, lw=0.7, shrinkA=1, shrinkB=1))
    off = 0.24
    ax.text(*(qr * (1 + off / np.linalg.norm(qr))), f"$\\mathbf{{R}}_{{{m}}}\\mathbf{{q}}$",
            color=lm.ACCENT, fontsize=8.5, ha="center", va="center")
    ax.text(*(kr * (1 + 0.22 / np.linalg.norm(kr))), f"$\\mathbf{{R}}_{{{n}}}\\mathbf{{k}}$",
            color=lm.BLUE, fontsize=8.5, ha="center", va="center")
    ax.text(q[0] + 0.1, q[1] + 0.02, "$\\mathbf{q}$", color=lm.ACCENT, alpha=0.6, fontsize=8)
    ax.text(k[0] + 0.05, k[1] - 0.17, "$\\mathbf{k}$", color=lm.BLUE, alpha=0.6, fontsize=8)
    ax.text(0, -0.62, f"score $=({qr[0]:.3f})({kr[0]:.3f})+({qr[1]:.3f})({kr[1]:.3f})"
            f"={score:.3f}$", ha="center", fontsize=8)
    ax.set_title(f"({tag}) query at $t={m}$, key at $s={n}$", loc="left")
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-0.78, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-1.7, 1.7], [0, 0], color="#CCCCCC", lw=0.6, zorder=0)
    ax.plot([0, 0], [-0.4, 1.65], color="#CCCCCC", lw=0.6, zorder=0)
lm.save(fig, __file__, "ch07_rope")
