"""Chapter 4, Section 6: putting a 7B fine-tune on one 80 GB GPU.

Bookkeeping estimates (no measurement), N = 7e9 parameters with the shape
d = 4096, L = 32, h = 32; micro-batch b = 4 sequences of s = 2048 tokens;
activation accounting of Korthikanti et al. (2022): per layer
s b d (34 + 5 h s / d) bytes; selective recomputation keeps 34 s b d;
full recomputation keeps each layer's 2 s b d input plus one layer's full
activations while it is being recomputed.  Temporary buffers, logits and
allocator overhead are ignored (budget a few GB on top in practice).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
N, d, L, h, s, b = 7e9, 4096, 32, 32, 2048, 4
G = 1e9
sbd = s * b * d
layer_full = sbd * 34 + 5 * h * s * s * b
A_all = L * layer_full / G
A_sel = L * 34 * sbd / G
A_full = (L * 2 * sbd + layer_full) / G
W, Gr, OPT, OPT8 = 2 * N / G, 2 * N / G, 12 * N / G, 6 * N / G
rows = [
    ("mixed-precision Adam,\nkeep every activation", [W, Gr, OPT, A_all], ""),
    ("+ recompute attention\nscores (selective)", [W, Gr, OPT, A_sel], ""),
    ("+ recompute every layer\n(full checkpointing)", [W, Gr, OPT, A_full], ""),
    ("+ 8-bit Adam states", [W, Gr, OPT8, A_full], ""),
    ("instead: optimizer\noffloaded to the CPU", [W, Gr, 0, A_full], "  + 84 GB in CPU memory"),
    ("instead: freeze the weights,\ntrain small adapters", [W, 0, 0, A_full], ""),
]
cols = ["#9AA3AE", lm.GOLD, lm.PURPLE, lm.BLUE]
names = ["weights", "gradients", "optimizer states (+ master)", "activations"]
fig, ax = lm.figure("wide", aspect=0.5)
for i, (lab, segs, note) in enumerate(rows):
    y = -i
    x = 0
    for v, c in zip(segs, cols):
        if v > 0:
            ax.barh(y, v, left=x, height=0.62, color=c, edgecolor="white", lw=0.7)
            if v > 9:
                ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.2,
                        color="white" if c in (lm.PURPLE, lm.BLUE) else "#333333")
        x += v
    ax.text(x + 2.0, y, f"{x:.0f} GB" + note, va="center", fontsize=8,
            color=lm.INK if x <= 80 else lm.CORAL, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)
ax.axvline(80, color=lm.INK, lw=0.9, ls=(0, (4, 3)))
ax.text(81, 0.62, "80 GB GPU", fontsize=7.6, color=lm.INK, va="bottom")
ax.axvline(24, color=lm.GRAY, lw=0.8, ls=(0, (2, 2)))
ax.text(25, 0.62, "24 GB", fontsize=7.6, color="#666666", va="bottom")
ax.set_yticks([-i for i in range(len(rows))])
ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 262); ax.set_ylim(-len(rows) + 0.4, 1.2)
ax.set_xlabel("GPU memory (GB)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc="lower right",
          bbox_to_anchor=(1.0, 0.02), fontsize=7.4, handlelength=1.1)
lm.save(fig, __file__, "ch04_diet")
for lab, segs, _ in rows:
    print(lab.replace("\n", " "), [round(v, 2) for v in segs], round(sum(segs), 1))
