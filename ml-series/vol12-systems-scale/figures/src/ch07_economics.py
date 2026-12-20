"""Chapter 7, Section 1: what a decode step reads, and what a token costs.

Idealised step-time model (the max model of Chapter 2), LLaMA-7B shape
(N = 6.7e9, L = 32, d = 4096, bf16), A100 80 GB peaks (312 TFLOP/s, 2.0 TB/s).
A decode step for B sequences, each with c cached tokens, moves
2N + B*c*k bytes (k = KV bytes per token) and does 2NB + 4LcdB FLOPs.
(a) Step-time decomposition against B for c = 2048 with standard multi-head
    attention, up to the batch at which the 80 GB are full.
(b) Cost per million generated tokens at an assumed price of $2 per GPU-hour,
    for three configurations. Dots: the batch at which memory is full.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BETA, MEM = 312e12, 2.0e12, 80e9
N, L, D = 6.7e9, 32, 4096
WB = 2 * N
K_MHA = 2 * L * D * 2           # 524,288 bytes per token
K_GQA = K_MHA // 4              # 8 KV heads instead of 32
PRICE = 2.0                      # dollars per GPU-hour (assumption)


def step(B, c, k):
    t_mem = (WB + B * c * k) / BETA
    t_cmp = (2 * N * B + 4 * L * c * D * B) / P
    return np.maximum(t_mem, t_cmp), t_mem, t_cmp


def bmax(c, k):
    return int((MEM - WB) // (c * k))


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                               gridspec_kw=dict(width_ratios=[1, 1.08], wspace=0.34))

# (a) decomposition
c = 2048
Bm = bmax(c, K_MHA)
B = np.arange(1, Bm + 1)
_, tm, tc = step(B, c, K_MHA)
tw = np.full_like(B, WB / BETA * 1e3, dtype=float)
tkv = B * c * K_MHA / BETA * 1e3
ax1.fill_between(B, 0, tw, color=lm.ACCENT, alpha=0.75, lw=0)
ax1.fill_between(B, tw, tw + tkv, color=lm.CORAL, alpha=0.55, lw=0)
ax1.plot(B, tc * 1e3, color=lm.BLUE, lw=1.6, ls="--")
ax1.text(30, 3.1, "read the weights", color="white", fontsize=8, ha="center")
ax1.text(39, 17, "read every\nsequence's\nKV cache", color=lm.CORAL, fontsize=8,
         ha="center", fontweight="bold")
ax1.annotate("arithmetic, at\npeak speed", xy=(50, tc[-13] * 1e3), xytext=(45, 11.5),
             fontsize=7.5, color=lm.BLUE, ha="center",
             arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=0.8))
ax1.axvline(Bm, color=lm.GRAY, lw=0.8, ls=":")
ax1.annotate("memory full:\nall 80 GB read\nevery step", xy=(Bm, 40), xytext=(10, 32),
             fontsize=8, color=lm.INK,
             arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.8))
ax1.set_xlim(0, Bm + 3)
ax1.set_ylim(0, 44)
ax1.set_xlabel("batch size $B$ (sequences)")
ax1.set_ylabel("time per decode step (ms)")
ax1.set_title("(a) one step, contexts of 2,048 tokens", loc="left", fontsize=8.5)

# (b) cost per million tokens
cfgs = [("MHA, $c=8192$", 8192, K_MHA, lm.GOLD),
        ("MHA, $c=2048$", 2048, K_MHA, lm.CORAL),
        ("8 KV heads, $c=2048$", 2048, K_GQA, lm.PURPLE),
        ("8 KV heads, $c=512$", 512, K_GQA, lm.GREEN)]
for name, c, k, col in cfgs:
    Bm = bmax(c, k)
    B = np.unique(np.round(np.logspace(0, np.log10(Bm), 200)).astype(int))
    t, _, _ = step(B, c, k)
    cost = PRICE / 3600 * t / B * 1e6
    ax2.plot(B, cost, color=col, lw=1.7)
    ax2.plot(B[-1], cost[-1], "o", color=col, ms=4.5, zorder=5)
    ax2.text(B[-1] * 1.15, cost[-1], f"{name}\nfull at $B={Bm}$", color=col,
             fontsize=7.3, va="center")
floor = PRICE / 3600 * 2 * N / P * 1e6
ax2.axhline(floor, color=lm.GRAY, lw=0.9, ls="--")
ax2.text(1.1, floor * 1.25, "if every FLOP were used", color=lm.GRAY, fontsize=7.5)
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlim(0.8, 4000)
ax2.set_ylim(0.015, 6)
ax2.set_xticks([1, 10, 100, 1000]); ax2.set_xticklabels(["1", "10", "100", "1000"])
ax2.set_yticks([0.02, 0.1, 1, 5]); ax2.set_yticklabels(["\\$0.02", "\\$0.10", "\\$1", "\\$5"])
ax2.set_xlabel("batch size $B$ (sequences)")
ax2.set_ylabel("cost per million output tokens")
ax2.set_title("(b) at \\$2 per GPU-hour", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_economics")
