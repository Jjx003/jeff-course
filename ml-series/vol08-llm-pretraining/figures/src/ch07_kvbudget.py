"""Chapter 7: what sharing keys and values buys.

Model shape: the published LLaMA-3-8B configuration (L = 32 layers,
H = 32 query heads of size 128, 8.03e9 parameters, 16-bit numbers). Its
real attention is GQA with G = 8 key/value heads; the MHA (G = 32) and
MQA (G = 1) curves are hypothetical variants of the same shape.
KV cache per token: 2 * L * G * d_head * 2 bytes.
(a) cache per sequence against context length;
(b) how many sequences fit on an 80 GB accelerator after the weights.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
L, H, dh, P = 32, 32, 128, 8.03e9
W = P * 2                       # bytes of weights
mem = 80e9
variants = [(32, "MHA, $G=32$", lm.CORAL), (8, "GQA, $G=8$ (actual)", A), (1, "MQA, $G=1$", lm.BLUE)]
n = np.linspace(1, 32768, 400)
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
for G, lab, col in variants:
    per_tok = 2 * L * G * dh * 2
    print(G, "bytes/token", per_tok, "GB at 8192:", per_tok * 8192 / 1e9)
    y = per_tok * n / 1e9
    ax.plot(n / 1024, y, color=col)
ax.axhline(W / 1e9, color=lm.GRAY, ls="--", lw=1.0)
ax.text(1, W / 1e9 + 0.4, "the weights: 16.1 GB", fontsize=7.2, color="#666666", va="bottom")
ax.text(20.5, 2 * L * 32 * dh * 2 * 20.5 * 1024 / 1e9 + 0.5, "MHA", color=lm.CORAL, fontsize=7.5,
        ha="right", va="bottom")
ax.text(31.5, 2 * L * 8 * dh * 2 * 32768 / 1e9 + 0.6, "GQA", color=A, fontsize=7.5, ha="right",
        va="bottom")
ax.text(31.5, 2 * L * 1 * dh * 2 * 32768 / 1e9 + 0.6, "MQA", color=lm.BLUE, fontsize=7.5,
        ha="right", va="bottom")
ax.set_xlim(0, 32); ax.set_ylim(0, 20)
ax.set_xticks([0, 8, 16, 24, 32]); ax.set_xticklabels(["0", "8K", "16K", "24K", "32K"])
ax.set_xlabel("context length (tokens)", labelpad=1)
ax.set_ylabel("KV cache per sequence (GB)", labelpad=2)
ax.set_title("(a) memory for one conversation", fontsize=8.5, loc="left")

ax = axs[1]
n2 = np.linspace(512, 131072, 600)
for G, lab, col in variants:
    per_tok = 2 * L * G * dh * 2
    seqs = (mem - W) / (per_tok * n2)
    ax.plot(n2 / 1024, seqs, color=col)
    print(G, "seqs at 8192:", (mem - W) / (per_tok * 8192))
ax.set_yscale("log"); ax.set_xscale("log", base=2)
ax.set_xlim(0.5, 128)
ax.set_xticks([0.5, 2, 8, 32, 128]); ax.set_xticklabels(["512", "2K", "8K", "32K", "128K"])
ax.set_ylim(0.3, 3e4)
ax.axhline(1, color=lm.INK, lw=0.6, ls=":")
ax.text(0.55, 1.15, "one sequence", fontsize=7, color=lm.INK, va="bottom")
fig.canvas.draw()
for G, lab, col in variants:
    per_tok = 2 * L * G * dh * 2
    f = lambda x: (mem - W) / (per_tok * x * 1024)
    x0 = 6.0
    p1 = ax.transData.transform((x0, f(x0)))
    p2 = ax.transData.transform((2 * x0, f(2 * x0)))
    ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    ax.text(x0, f(x0) * 1.25, lab, color=col, fontsize=7.3, rotation=ang,
            rotation_mode="anchor", ha="center", va="bottom")
ax.set_xlabel("context length (tokens)", labelpad=1)
ax.set_ylabel("sequences that fit in 80 GB", labelpad=2)
ax.set_title("(b) conversations served at once", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch07_kvbudget")
