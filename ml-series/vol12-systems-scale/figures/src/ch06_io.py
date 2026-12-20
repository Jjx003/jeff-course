"""Chapter 6, Section 3: HBM traffic and arithmetic intensity of attention.

One head, bf16, head width d = 128, forward pass, no mask. FLOPs 4 n^2 d.
HBM bytes (see the chapter for the counts):
  eager, five kernels (matmul, scale, mask, softmax, matmul): 16 n^2 + 8 n d
  standard, three kernels (matmul, fused softmax, matmul):      8 n^2 + 8 n d
  FlashAttention, B_r = 128 rows per query block, every K/V
  re-read counted as HBM traffic:                    4 n d + 4 n^2 d / B_r
  minimum (read Q, K, V once, write O once):                    8 n d
(b) places the n = 4096 kernels on the A100 roofline (312 TFLOP/s bf16,
2.0 TB/s), as in Chapter 2.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
d, Br = 128, 128
P, beta = 312e12, 2.0e12
n = np.logspace(np.log10(256), np.log10(65536), 300)
eager = 16 * n**2 + 8 * n * d
std = 8 * n**2 + 8 * n * d
fa = 4 * n * d + 4 * n**2 * d / Br
mn = 8 * n * d

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.7),
                             gridspec_kw=dict(wspace=0.55))
for y, c, lab in [(eager, lm.CORAL, "eager"),
                  (std, lm.GOLD, "3 kernels"),
                  (fa, lm.GREEN, "Flash"),
                  (mn, lm.ACCENT, "minimum")]:
    a1.plot(n, y, color=c)
    a1.text(n[-1] * 1.15, y[-1], lab, color=c, fontsize=7.4, ha="left", va="center")
a1.set_xscale("log", base=2); a1.set_yscale("log")
a1.set_xticks([2**k for k in range(8, 17, 2)])
a1.set_xticklabels(["256", "1K", "4K", "16K", "64K"])
a1.set_yticks([1e6, 1e8, 1e10]); a1.set_yticklabels(["1 MB", "100 MB", "10 GB"])
a1.set_ylim(3e5, 2e11); a1.set_xlim(200, 65536)
a1.spines["right"].set_visible(False)
a1.set_xlabel("sequence length $n$ (tokens)")
a1.set_ylabel("HBM bytes, one head, forward")
a1.set_title("(a) traffic", loc="left", fontsize=8.5)

I = np.logspace(0, 4, 300)
a2.fill_between(I, 1e11, np.minimum(P, I * beta), color=lm.GRAY, alpha=0.10, lw=0)
a2.plot(I, np.minimum(P, I * beta) / 1e12, color=lm.INK, lw=1.6)
a2.fill_between(I, 0.1, np.minimum(P, I * beta) / 1e12, color=lm.GRAY, alpha=0.10, lw=0)
n0 = 4096
W = 4 * n0**2 * d
pts = [(W / (16 * n0**2 + 8 * n0 * d), lm.CORAL, "eager"),
       (W / (8 * n0**2 + 8 * n0 * d), lm.GOLD, "3 kernels"),
       (W / (4 * n0 * d + 4 * n0**2 * d / Br), lm.GREEN, "FlashAttention"),
       (W / (8 * n0 * d), lm.ACCENT, "minimum")]
for Ii, c, lab in pts:
    yv = min(P, Ii * beta) / 1e12
    a2.plot([Ii], [yv], "o", ms=5, color=c, zorder=5)
    if lab == "minimum":
        a2.text(Ii, yv * 1.35, f"{lab}, $I={Ii:.0f}$", color=c, fontsize=7.4, ha="center", va="bottom")
    else:
        a2.text(Ii * 1.35, yv * 0.82, f"{lab}, $I={Ii:.0f}$", color=c, fontsize=7.4, ha="left",
                va="top")
    print(lab, Ii, yv)
a2.axvline(P / beta, color=lm.GRAY, lw=0.6, ls=":")
a2.text(P / beta * 1.1, 1.3, "ridge\n156", fontsize=7.2, color="#666666")
a2.set_xscale("log"); a2.set_yscale("log")
a2.set_xlim(1, 1e4); a2.set_ylim(1, 1200)
a2.set_xlabel("arithmetic intensity (FLOP/byte)")
a2.set_ylabel("attainable TFLOP/s (A100)")
a2.set_title("(b) on the roofline, $n = 4096$", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_io")
