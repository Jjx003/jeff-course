"""Chapter 4: the GRU update h_t = (1 - z) * h_{t-1} + z * htilde_t, drawn in a
two-unit state space.

  ch04_gru_geometry.pdf  (a) one shared update value z: the new state slides
                         along the segment from the old state to the candidate;
                         (b) one z per unit: the new state can be anywhere in
                         the box with those two points as opposite corners.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

hp = np.array([-0.6, 0.55])
nc = np.array([0.75, -0.35])

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35),
                        gridspec_kw=dict(wspace=0.12))
for ax in axs:
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec="#dddddd", lw=0.6))
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("unit 1", fontsize=8, labelpad=1)
    ax.plot(*hp, "o", color=lm.GRAY, ms=5, zorder=4)
    ax.plot(*nc, "o", color=lm.CORAL, ms=5, zorder=4)
    ax.text(hp[0] - 0.05, hp[1] + 0.11, "$\\mathbf{h}_{t-1}$", fontsize=8.5, color=lm.INK,
            ha="center")
    ax.text(nc[0] + 0.02, nc[1] - 0.2, "candidate $\\tilde{\\mathbf{h}}_t$", fontsize=8,
            color=lm.CORAL, ha="center")
axs[0].set_ylabel("unit 2", fontsize=8, labelpad=1)
axs[1].set_yticklabels([])

# (a) scalar z
ax = axs[0]
ax.plot([hp[0], nc[0]], [hp[1], nc[1]], color=lm.ACCENT, lw=1.4, zorder=2)
for z in [0.25, 0.5, 0.75]:
    p = (1 - z) * hp + z * nc
    ax.plot(*p, "o", color=lm.ACCENT, ms=3.5, zorder=3)
    ax.text(p[0] + 0.05, p[1] + 0.05, f"$z={z:g}$", fontsize=7.5, color=lm.ACCENT)
ax.set_title("(a) one $z$ for all units", loc="left", fontsize=8.5)

# (b) per-unit z
ax = axs[1]
lo = np.minimum(hp, nc)
wh = np.abs(nc - hp)
ax.add_patch(Rectangle(lo, *wh, fc=lm.ACCENT, alpha=0.10, ec=lm.ACCENT, lw=0.8, ls="--",
                       zorder=1))
for z, lab, off in [((0.9, 0.1), "$\\mathbf{z}=(0.9,\\,0.1)$", (-0.05, 0.1)),
                    ((0.1, 0.9), "$\\mathbf{z}=(0.1,\\,0.9)$", (0.06, -0.03))]:
    p = (1 - np.array(z)) * hp + np.array(z) * nc
    ax.plot(*p, "o", color=lm.ACCENT, ms=3.5, zorder=3)
    ax.text(p[0] + off[0], p[1] + off[1], lab, fontsize=7.5, color=lm.ACCENT,
            ha="center" if off[0] < 0 else "left")
    print(z, p)
ax.set_title("(b) one $z$ per unit", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_gru_geometry")
