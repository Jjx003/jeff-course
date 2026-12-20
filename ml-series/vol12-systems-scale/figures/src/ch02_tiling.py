"""Chapter 2: how tiling raises the intensity of a matrix multiplication.

n x n by n x n product, bf16 (2 bytes per number), computed in b x b tiles
held in fast on-chip memory.  Reads = 2 n^3 / b numbers (counted exactly by
the tiled_matmul listing in the chapter, verified here for n = 64), plus n^2
numbers written.  Intensity relative to the memory feeding the tiles:
2 n^3 FLOPs / (bytes moved)  ~  b / 2  FLOP/byte.  Roofline: A100 peaks.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")


def count_reads(n, b):
    reads = 0
    for i in range(0, n, b):
        for j in range(0, n, b):
            for k in range(0, n, b):
                reads += 2 * b * b
    return reads


for b in [1, 2, 4, 8, 16, 32, 64]:            # check the formula by counting
    assert count_reads(64, b) == 2 * 64**3 // b

n = 4096
bs = 2 ** np.arange(0, 13)                     # tile sizes 1 ... 4096
bytes_moved = 2 * (2 * n**3 / bs + n * n)
flops = 2 * n**3
I = flops / bytes_moved
P, BW = 312e12, 2.0e12

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(wspace=0.36))
ax.plot(bs, bytes_moved / 1e9, "-o", color=lm.ACCENT, ms=3.2, lw=1.5)
ax.axhline(2 * 3 * n * n / 1e9, color=lm.GREEN, lw=1, ls=(0, (4, 2)))
ax.text(1.1, 2 * 3 * n * n / 1e9 * 0.82, "ideal: each matrix moved once (0.1 GB)",
        fontsize=7.3, color=lm.GREEN, va="top")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
ax.set_xticklabels(["1", "4", "16", "64", "256", "1024", "4096"])
ax.set_yticks([0.1, 1, 10, 100])
ax.set_yticklabels(["0.1", "1", "10", "100"])
ax.minorticks_off()
ax.set_ylim(0.04, 800)
ax.set_xlabel("tile size $b$")
ax.set_ylabel("GB moved (one $n=4096$ matmul)")
ax.text(1.5, bytes_moved[0] / 1e9 * 1.25, "no reuse: 275 GB", fontsize=7.3,
        color=lm.ACCENT, va="bottom")
lm.annotate(ax, "each doubling of $b$\nhalves the traffic", (32, bytes_moved[5] / 1e9),
            (90, 30))
ax.axvspan(64, 256, color=lm.GOLD, alpha=0.15, lw=0)
ax.text(128, 0.33, "typical\non-chip\ntiles", fontsize=7, ha="center", va="center",
        color=lm.WARN)
ax.set_title("(a) traffic falls as $1/b$", loc="left", fontsize=8.5, pad=3)

Il = np.logspace(-1, 3.6, 400)
bx.plot(Il, np.minimum(P, Il * BW) / 1e12, color=lm.INK, lw=1.6)
sel = [1, 4, 16, 64, 256, 1024]
for b in sel:
    Ib = flops / (2 * (2 * n**3 / b + n * n))
    y = min(P, Ib * BW) / 1e12
    col = lm.CORAL if Ib < P / BW else lm.BLUE
    bx.plot([Ib], [y], "o", ms=4.3, color=col, mec="white", mew=0.6, zorder=5)
    if b == 256:
        bx.text(Ib / 1.3, y * 1.25, f"$b={b}$", fontsize=7.2, color=col, ha="right",
                va="bottom")
    elif Ib < P / BW:
        bx.text(Ib * 1.25, y * 0.62, f"$b={b}$", fontsize=7.2, color=col, ha="left",
                va="center")
    else:
        bx.text(Ib, y * 0.6, f"$b={b}$", fontsize=7.2, color=col, ha="center",
                va="top")
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xlim(0.2, 3000); bx.set_ylim(0.5, 900)
bx.set_xticks([1, 10, 100, 1000]); bx.set_xticklabels(["1", "10", "100", "1000"])
bx.set_yticks([1, 10, 100]); bx.set_yticklabels(["1", "10", "100"])
bx.minorticks_off()
bx.set_xlabel("intensity $\\approx b/2$ (FLOP/byte)")
bx.set_ylabel("attainable TFLOP/s (A100)")
bx.set_title("(b) the same matmul slides up the roof", loc="left", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch02_tiling")
print("I at b:", dict(zip(bs.tolist(), np.round(I, 1).tolist())))
