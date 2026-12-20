"""Chapter 5, Section 3: ZeRO's three stages.

(a) Who holds what with p = 4 GPUs. Each row is one GPU's view of the
model states for mixed-precision Adam (2 + 2 + 12 bytes per parameter),
each pile cut into p shards; a filled block is held by that GPU.
(b) Model-state memory per GPU for a 70B-parameter model against p:
  plain data parallel 16N; ZeRO-1 4N + 12N/p; ZeRO-2 2N + 14N/p;
  ZeRO-3 16N/p.  (Activations and buffers not included.)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
p = 4
piles = [("bf16 weights", 2, "#9AA3AD"), ("bf16 gradients", 2, lm.GOLD), ("fp32 master + Adam $m$, $v$", 12, lm.PURPLE)]
stages = [("plain data parallel", (False, False, False), "16"),
          ("ZeRO-1: shard optimizer states", (False, False, True), "7"),
          ("ZeRO-2: ... and gradients", (False, True, True), "5.5"),
          ("ZeRO-3: ... and weights", (True, True, True), "4")]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.1))
gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.28)
ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1])
rh, rg, sg = 0.19, 0.045, 0.40
y = 0
ytop = 4 * (p * (rh + rg) + sg)
for si, (name, sharded, label) in enumerate(stages):
    y0 = ytop - (si + 1) * (p * (rh + rg) + sg) + sg
    for g in range(p):
        yy = y0 + (p - 1 - g) * (rh + rg)
        x = 0.0
        for (pname, w, c), sh in zip(piles, sharded):
            for k in range(p):
                held = (not sh) or (k == g)
                ax.add_patch(Rectangle((x + k * w / p, yy), w / p, rh,
                                       fc=c if held else "white",
                                       ec="white" if held else "#D5D8DC", lw=0.6))
            x += w + 0.25
        ax.text(-0.2, yy + rh / 2, f"GPU {g}", ha="right", va="center", fontsize=7, color="#666666")
    ax.text(0, y0 + p * (rh + rg) + 0.03, name, fontsize=7.8, fontweight="bold", color=lm.INK,
            va="bottom")
    ax.text(17.6, y0 + p * (rh + rg) / 2, label, fontsize=8, va="center", ha="center", color=lm.INK)
# pile headers
lx = 0.0
for pname, w, c in piles:
    ax.add_patch(Rectangle((lx, -0.36), 0.45, 0.17, fc=c, ec="none"))
    ax.text(lx + 0.6, -0.275, pname, va="center", fontsize=7, color="#444444")
    lx += 5.3 if w == 2 else 0
ax.text(17.6, ytop + 0.0, "bytes per\nparameter", fontsize=7, va="bottom", ha="center", color="#444444")
ax.set_xlim(-1.6, 18.8); ax.set_ylim(-0.42, ytop + 0.3)
ax.axis("off")
ax.set_title("(a) who holds what, $p = 4$", loc="left", fontsize=9, pad=2)

N = 70e9
pp = np.logspace(0, np.log10(1024), 200)
curves = [("data parallel", 16 * N * np.ones_like(pp), lm.GRAY),
          ("ZeRO-1", 4 * N + 12 * N / pp, lm.PURPLE),
          ("ZeRO-2", 2 * N + 14 * N / pp, lm.GOLD),
          ("ZeRO-3", 16 * N / pp, lm.ACCENT)]
for name, m, c in curves:
    bx.plot(pp, m / 1e9, color=c)
bx.axhline(80, color=lm.CORAL, lw=0.8, ls="--")
bx.text(1000, 80 / 1.5, "one 80 GB GPU", fontsize=7.4, color=lm.CORAL, ha="right")
bx.text(1.3, 1120 * 1.25, "data parallel", fontsize=7.4, color="#666666")
bx.text(1024, 280 * 1.18, "ZeRO-1", fontsize=7.4, color=lm.PURPLE, ha="right")
bx.text(1024, 140 * 1.18, "ZeRO-2", fontsize=7.4, color="#9a7414", ha="right")
bx.text(30, 4, "ZeRO-3", fontsize=7.4, color=lm.ACCENT)
pfit = 16 * N / 80e9
bx.plot([pfit], [80], "o", color=lm.ACCENT, ms=4, zorder=5)
lm.annotate(bx, "fits at $p = 14$", (pfit, 80), (2.2, 12), color=lm.ACCENT)
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xticks([1, 8, 64, 512]); bx.set_xticklabels(["1", "8", "64", "512"])
bx.set_yticks([1, 10, 100, 1000]); bx.set_yticklabels(["1", "10", "100", "1000"])
bx.set_ylim(0.7, 3000); bx.set_xlim(1, 1024)
bx.set_xlabel("number of GPUs $p$")
bx.set_ylabel("model states per GPU (GB)")
bx.set_title("(b) a 70B model", loc="left", fontsize=9)
lm.save(fig, __file__, "ch05_zero")
