"""Chapter 6, Section 4: causal masking at the level of tiles.

(a) The n x n score matrix of a causal attention head cut into T x T tiles
    (T = 8 here): tiles strictly above the diagonal are entirely masked and
    are skipped; tiles on the diagonal are partly masked; tiles below are
    computed in full. Inside the diagonal tiles, the masked entries are shown.
(b) Fraction of tiles a causal kernel must touch, T(T+1)/2 / T^2, against the
    number of tiles per row, compared with the fraction of *entries* that
    are unmasked, (n+1)/(2n) -> 1/2.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.25),
                             gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.15]))
T, b = 8, 4          # tiles per row, entries per tile side (for the drawing)
for i in range(T):
    for j in range(T):
        x, y = j, T - 1 - i
        if j > i:
            a1.add_patch(Rectangle((x, y), 1, 1, fc="white", ec="#DDDDDD", lw=0.5))
        elif j < i:
            a1.add_patch(Rectangle((x, y), 1, 1, fc=lm.ACCENT, ec="white", lw=0.8, alpha=0.85))
        else:
            a1.add_patch(Rectangle((x, y), 1, 1, fc="white", ec="white", lw=0.8))
            for r in range(b):
                for c in range(b):
                    if c <= r:
                        a1.add_patch(Rectangle((x + c / b, y + 1 - (r + 1) / b), 1 / b, 1 / b,
                                               fc=lm.GOLD, ec="white", lw=0.3))
            a1.add_patch(Rectangle((x, y), 1, 1, fc="none", ec=lm.GOLD, lw=0.8))
a1.set_xlim(0, T); a1.set_ylim(0, T); a1.set_aspect("equal")
a1.set_xticks([]); a1.set_yticks([])
for sp in a1.spines.values():
    sp.set_visible(False)
a1.set_xlabel("key blocks $j$ $\\rightarrow$", fontsize=8)
a1.set_ylabel("$\\leftarrow$ query blocks $i$", fontsize=8)
a1.set_title("(a) tiles of a causal head", loc="left", fontsize=8.5)
a1.text(5.0, 7.25, "skipped", fontsize=8, color="#888888", ha="center")
a1.text(2.0, 1.4, "full", fontsize=8.5, color="white", ha="center")
a1.text(6.35, 4.75, "diagonal:\npartly\nmasked", fontsize=8.5, color=lm.WARN, ha="center", va="center")

Ts = np.arange(1, 65)
a2.plot(Ts, (Ts + 1) / (2 * Ts), color=lm.ACCENT)
a2.plot(Ts, Ts * 0 + 0.5, color=lm.GRAY, lw=0.8, ls="--")
a2.plot([T], [(T + 1) / (2 * T)], "o", ms=4, color=lm.ACCENT)
a2.text(T + 2, (T + 1) / (2 * T) + 0.02, f"$T={T}$: {(T + 1) / (2 * T):.4g}", fontsize=7.5)
a2.text(40, 0.47, "limit 1/2", fontsize=7.8, color="#666666", va="top")
a2.set_xlim(0, 64); a2.set_ylim(0.4, 1.02)
a2.set_xlabel("tiles per row, $T = n / B$")
a2.set_ylabel("fraction of tiles computed")
a2.set_title("(b) work saved", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_causal")
