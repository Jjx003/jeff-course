"""Chapter 8, Section 7: idealised GPU energy per generated token.

The max(memory, compute) step-time model of Chapters 2 and 7 on an A100
(312 TFLOP/s bf16, 2.0 TB/s, 80 GB), with the GPU assumed to draw its full
400 W board power throughout (no host, network, cooling or idle time).
A decode step for B sequences, each with c = 2048 cached tokens, moves
W + B*c*k bytes (W = weight bytes, k = KV bytes per token) and does
B*(2N + 4*L*c*d) FLOPs.  Energy per token = 400 W * t_step / B.
Configurations (hypothetical but typical shapes):
  7B  bf16: N = 6.7e9, L = 32, d = 4096, 8 KV heads of 128 -> k = 131,072 B
  7B  int4 weights (0.5 bytes/param), KV cache still bf16
  1.3B bf16 "student": N = 1.3e9, L = 24, d = 2048, 4 KV heads of 128 -> k = 49,152 B
Curves stop where the 80 GB are full.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BETA, MEM, WATT, C = 312e12, 2.0e12, 80e9, 400.0, 2048
cfgs = [  # name, N, weight bytes/param, L, d, k, colour
    ("7B, 16-bit weights", 6.7e9, 2.0, 32, 4096, 2 * 32 * 1024 * 2, lm.ACCENT),
    ("7B, 4-bit weights", 6.7e9, 0.5, 32, 4096, 2 * 32 * 1024 * 2, lm.PURPLE),
    ("1.3B student, 16-bit", 1.3e9, 2.0, 24, 2048, 2 * 24 * 512 * 2, lm.CORAL),
]
fig, ax = lm.figure("text", aspect=0.6)
for name, N, bpp, L, d, k, col in cfgs:
    W = N * bpp
    bmax = int((MEM - W) // (C * k))
    B = np.unique(np.round(np.geomspace(1, bmax, 200)).astype(int))
    t = np.maximum((W + B * C * k) / BETA, B * (2 * N + 4 * L * C * d) / P)
    e = WATT * t / B
    ax.plot(B, e, color=col, lw=1.8)
    ax.plot(B[-1], e[-1], "o", color=col, ms=4)
    floor = WATT * C * k / BETA
    print(f"{name}: B=1 {e[0]:.3f} J, B=64 {np.interp(64, B, e):.4f} J, Bmax={bmax} {e[-1]:.4f} J,"
          f" KV floor {floor:.4f} J, compute floor {WATT * (2 * N + 4 * L * C * d) / P:.4f} J")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 3000); ax.set_ylim(0.008, 5)
ax.set_xlabel("sequences in the decode batch $B$")
ax.set_ylabel("joules per generated token\n(GPU only, idealised)")
ax.text(1.15, 3.3, "7B, 16-bit weights", color=lm.ACCENT, fontsize=7.8)
lm.annotate(ax, "7B, 4-bit weights", xy=(2.5, 0.31), xytext=(4.5, 1.3), color=lm.PURPLE)
lm.annotate(ax, "1.3B student, 16-bit", xy=(3.0, 0.19), xytext=(1.1, 0.035), color=lm.CORAL)
lm.annotate(ax, "large batches: each token pays\nmainly to read its own KV cache",
            xy=(235, 0.07), xytext=(30, 0.45), color=lm.INK)
ax.text(1500, 0.011, "dots: GPU\nmemory full", fontsize=7, color="#666666", ha="center")
lm.save(fig, __file__, "ch08_tokenenergy")
