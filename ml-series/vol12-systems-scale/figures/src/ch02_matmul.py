"""Chapter 2: the arithmetic intensity of a matrix multiplication.

C (M x N) = A (M x K) B (K x N) in bf16 (2 bytes per number), each matrix
read or written exactly once (the ideal that tiling approaches):
    I = 2MKN / (2 (MK + KN + MN)) = MKN / (MK + KN + MN)   FLOP/byte.
(a) I over (M, K = N); contours at the A100 and H100 ridge points.
(b) roofline-attainable fraction of peak vs. M for a 4096 x 4096 weight
    matrix (an LLM-sized linear layer), with I ~ M for small M.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import lmstyle as lm

lm.setup(accent="424949")


def imm(M, K, N):
    return M * K * N / (M * K + K * N + M * N)


RA, RH = 312 / 2.0, 989 / 3.35

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                             gridspec_kw=dict(wspace=0.48, width_ratios=[1.1, 1]))
m = np.logspace(0, np.log10(16384), 300)
k = np.logspace(np.log10(64), np.log10(16384), 300)
MM, KK = np.meshgrid(m, k)
I = imm(MM, KK, KK)
pc = ax.pcolormesh(MM, KK, I, cmap=lm.cmap("accent"), norm=LogNorm(1, 60000),
                   shading="auto", rasterized=True)
cs = ax.contour(MM, KK, I, levels=[RA, RH], colors=[lm.CORAL, lm.PURPLE],
                linewidths=1.3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("$M$ (rows of $A$: tokens in the batch)")
ax.set_ylabel("$K = N$ (layer width)")
ticks = [1, 10, 100, 1000, 10000]
ax.set_xticks(ticks); ax.set_xticklabels(["1", "10", "100", "1000", "$10^4$"])
ax.set_yticks([100, 1000, 10000]); ax.set_yticklabels(["100", "1000", "$10^4$"])
ax.minorticks_off()
bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
ax.text(120, 9000, "156 (A100)", color=lm.CORAL, fontsize=7.2, ha="right", va="center",
        bbox=bb)
ax.text(400, 9000, "295 (H100)", color=lm.PURPLE, fontsize=7.2, ha="left", va="center",
        bbox=bb)
ax.text(2.2, 180, "memory-\nbound", fontsize=7.8, color=lm.INK, style="italic")
ax.text(1800, 300, "compute-\nbound", fontsize=7.8, color=lm.INK, style="italic")
for (x, y, lab, ha) in [(1, 4096, "decode, one user", "left"),
                         (8192, 4096, "training batch", "right")]:
    ax.plot([x], [y], "o", ms=4.5, color=lm.GOLD, mec="white", mew=0.6, zorder=5, clip_on=False)
    ax.text(x * (1.25 if ha == "left" else 0.8), y * 0.72, lab, fontsize=7, ha=ha,
            va="top", color=lm.INK)
cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
cb.set_label("FLOP/byte", fontsize=7.5, labelpad=1)
cb.set_ticks([1, 10, 100, 1000, 10000]); cb.set_ticklabels(["1", "10", "100", "$10^3$", "$10^4$"])
cb.ax.minorticks_off()
cb.ax.tick_params(labelsize=7)
ax.set_title("(a) intensity of an $M\\times K$ by $K\\times N$ product", loc="left",
             fontsize=8.5, pad=3)

M = np.logspace(0, 4.2, 400)
Ik = imm(M, 4096, 4096)
for R, col, nm, yo in [(RA, lm.CORAL, "A100", 0.0), (RH, lm.PURPLE, "H100", 0.0)]:
    frac = np.minimum(1, Ik / R)
    bx.plot(M, frac * 100, color=col, lw=1.8)
    Mstar = M[np.argmin(np.abs(Ik - R))]
    bx.plot([Mstar], [100], "o", ms=3.5, color=col)
bx.text(60, 75, "A100", color=lm.CORAL, fontsize=7.8, ha="right")
bx.text(230, 50, "H100", color=lm.PURPLE, fontsize=7.8, ha="left")
bx.set_xscale("log")
bx.set_xlim(1, 16000); bx.set_ylim(0, 108)
bx.set_xticks(ticks); bx.set_xticklabels(["1", "10", "100", "1000", "$10^4$"])
bx.minorticks_off()
bx.set_xlabel("$M$ (tokens multiplied by one $4096\\times4096$ matrix)")
bx.set_ylabel("attainable % of peak")
bx.set_title("(b) the knee: batch until you hit the roof", loc="left", fontsize=8.5,
             pad=3)
lm.annotate(bx, "one token:\nunder 1%", (1.1, 0.9), (1.6, 42))
for R, col in [(RA, lm.CORAL), (RH, lm.PURPLE)]:
    Ms = R * 4096 / (4096 - 2 * R)   # solves imm(M,4096,4096) = R
    bx.axvline(Ms, color=col, lw=0.6, ls=":", ymax=100 / 108)
    print("knee M", Ms)
lm.save(fig, __file__, "ch02_matmul")
