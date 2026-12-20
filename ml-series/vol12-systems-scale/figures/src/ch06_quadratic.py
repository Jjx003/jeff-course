"""Chapter 6, Section 1: the quadratic intermediate.

(a) One attention head, bf16 (2 bytes per number), head width d = 128: bytes
    of the n x n score matrix S (2 n^2) against the inputs and output
    Q, K, V, O together (4 n d numbers = 8 n d bytes), with two A100
    capacities for scale: 192 KB of on-chip SRAM per SM, 40 MB of L2.
(b) Memory a training step must keep for the backward pass, for the
    attention scores only, in a 7B-shaped model (L = 32 layers, h = 32 heads,
    micro-batch 1). Standard: 5 h s^2 bytes per layer (Chapter 4,
    Korthikanti et al. 2022). FlashAttention: one fp32 log-sum-exp per row,
    4 h s bytes per layer.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
d = 128
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                             gridspec_kw=dict(wspace=0.36))
n = np.logspace(np.log10(128), np.log10(131072), 300)
S = 2 * n**2
QKVO = 8 * n * d
a1.plot(n, S, color=lm.CORAL)
a1.plot(n, QKVO, color=lm.ACCENT)
for y, lab, x, ha in [(192e3, "192 KB: SRAM of one SM", 1.25e5, "right"),
                      (40e6, "40 MB: whole L2 cache", 140, "left")]:
    a1.axhline(y, color=lm.GRAY, lw=0.6, ls=":")
    a1.text(x, y * 1.35, lab, fontsize=7.2, color="#666666", ha=ha)
a1.set_xscale("log", base=2); a1.set_yscale("log")
a1.set_xticks([2**k for k in range(8, 18, 2)])
a1.set_xticklabels(["256", "1K", "4K", "16K", "64K"])
a1.set_yticks([1e5, 1e7, 1e9, 1e11]); a1.set_yticklabels(["100 KB", "10 MB", "1 GB", "100 GB"])
a1.set_ylim(2e4, 1e11)
a1.set_xlabel("sequence length $n$ (tokens)")
a1.set_ylabel("bytes, one head")
a1.set_title("(a) the score matrix vs. everything else", loc="left", fontsize=8.5)
a1.text(9000, 2 * 9000**2 * 2.2, r"$\mathbf{S}$: $2n^2$ bytes", color=lm.CORAL, fontsize=8, ha="right")
a1.text(30000, 8 * 30000 * d / 14, r"$\mathbf{Q,K,V,O}$: $8nd_k$", color=lm.ACCENT, fontsize=8, ha="center")
a1.plot([4 * d], [8 * 4 * d * d], "o", ms=3.5, color=lm.INK, zorder=5)
lm.annotate(a1, "equal at\n$n = 4d_k = 512$", (4 * d, 8 * 4 * d * d), (1400, 3.2e4), color=lm.INK)

L, h = 32, 32
s = np.logspace(np.log10(1024), np.log10(131072), 300)
std = L * 5 * h * s**2
fa = L * 4 * h * s
a2.plot(s, std, color=lm.CORAL)
a2.plot(s, fa, color=lm.GREEN)
a2.axhline(80e9, color=lm.GRAY, lw=0.6, ls=":")
a2.text(1100, 80e9 * 1.5, "80 GB: one A100's HBM", fontsize=7.2, color="#666666")
a2.set_xscale("log", base=2); a2.set_yscale("log")
a2.set_xticks([2**k for k in range(10, 18, 2)])
a2.set_xticklabels(["1K", "4K", "16K", "64K"])
a2.set_yticks([1e6, 1e8, 1e10, 1e12, 1e14])
a2.set_yticklabels(["1 MB", "100 MB", "10 GB", "1 TB", "100 TB"])
a2.set_ylim(3e5, 3e14)
a2.set_xlabel("sequence length $n$ (tokens)")
a2.set_ylabel("bytes kept for backward")
a2.set_title("(b) attention memory to train, 7B shape", loc="left", fontsize=8.5)
a2.text(9000, L * 5 * h * 9000**2 * 3.0, "standard: $5hn^2$\nper layer", color=lm.CORAL,
        fontsize=8, ha="right")
a2.text(20000, L * 4 * h * 20000 * 8, "FlashAttention:\n$4hn$ per layer", color=lm.GREEN,
        fontsize=8, ha="center")
print("std at 4096:", L * 5 * h * 4096**2 / 1e9, "GB; fa:", L * 4 * h * 4096 / 1e6, "MB")
lm.save(fig, __file__, "ch06_quadratic")
