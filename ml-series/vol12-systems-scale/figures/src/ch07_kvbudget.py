"""Chapter 7, Section 4: the KV-cache budget of one 80 GB GPU.

LLaMA-7B shape (N = 6.7e9, L = 32, d = 4096, d_head = 128). KV bytes per
token = 2 * L * h_kv * d_head * b. Configurations: standard multi-head
attention (32 KV heads) in bf16; 8 KV heads (grouped-query attention); 8 KV
heads with the cache in 8 bits; and the same with 4-bit weights (plus one
16-bit scale per group of 128, i.e. 4.125 bits per weight). Idealised: no
memory is reserved for activations or the runtime.
(a) How 80 GB is spent with contexts of 4,096 tokens.
(b) Sequences that fit, against context length.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
MEM, N, L, DH = 80e9, 6.7e9, 32, 128
cfgs = [("bf16 weights, 32 KV heads", 2.0, 32, 2, lm.CORAL),
        ("bf16 weights, 8 KV heads", 2.0, 8, 2, lm.PURPLE),
        ("+ 8-bit KV cache", 2.0, 8, 1, lm.BLUE),
        ("+ 4-bit weights", 4.125 / 8, 8, 1, lm.GREEN)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                               gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.28))
C = 4096
for i, (name, wb, hkv, kb, col) in enumerate(cfgs):
    y = len(cfgs) - 1 - i
    W = N * wb / 1e9
    per = 2 * L * hkv * DH * kb * C / 1e9
    n = int((MEM / 1e9 - W) // per)
    ax1.add_patch(Rectangle((0, y + 0.18), W, 0.64, fc=lm.ACCENT, alpha=0.85, ec="white", lw=0.4))
    # draw each sequence's cache as a stripe (merge if too thin)
    for j in range(n):
        ax1.add_patch(Rectangle((W + j * per, y + 0.18), per, 0.64, fc=col,
                                alpha=0.75 if j % 2 == 0 else 0.5, ec="none"))
    ax1.text(-1.5, y + 0.5, name, ha="right", va="center", fontsize=7.6, color=col)
    ax1.text(W + n * per + 1.2, y + 0.5, f"{n}", ha="left", va="center", fontsize=8,
             color=col, fontweight="bold")
    print(name, "W=%.2f GB, per seq %.3f GB, n=%d" % (W, per, n))
ax1.text(13.4 / 2, len(cfgs) - 0.5, "weights", color="white", fontsize=7.5, ha="center", va="center")
ax1.set_xlim(0, 86); ax1.set_ylim(0, len(cfgs))
ax1.set_yticks([]); ax1.spines["left"].set_visible(False)
ax1.set_xticks([0, 20, 40, 60, 80])
ax1.set_xlabel("GPU memory (GB); one stripe = one 4,096-token cache")
ax1.set_title("(a) sequences that fit at 4,096 tokens", loc="left", fontsize=8.5)

ctx = np.logspace(np.log10(256), np.log10(131072), 200)
for name, wb, hkv, kb, col in cfgs:
    n = np.floor((MEM - N * wb) / (2 * L * hkv * DH * kb * ctx))
    n = np.where(n >= 1, n, np.nan)
    short = {"bf16 weights, 32 KV heads": "32 KV heads", "bf16 weights, 8 KV heads": "8 KV heads"}.get(name, name)
    ax2.plot(ctx, n, color=col, lw=1.6, ls="--" if "4-bit" in name else "-", label=short)
def nfit(wb, hkv, kb, x):
    return (MEM - N * wb) / (2 * L * hkv * DH * kb * x)


ax2.set_xscale("log", base=2); ax2.set_yscale("log")
ax2.set_xticks([256, 2048, 16384, 131072]); ax2.set_xticklabels(["256", "2K", "16K", "128K"])
ax2.set_yticks([1, 10, 100, 1000]); ax2.set_yticklabels(["1", "10", "100", "1000"])
ax2.set_ylim(0.8, 6000)
ax2.set_xlabel("context length (tokens)")
ax2.set_ylabel("sequences that fit")
ax2.set_title("(b) the same, at every length", loc="left", fontsize=8.5)
ax2.axhline(1, color=lm.GRAY, lw=0.5, ls=":")
ax2.text(9000, 1.15, "one sequence", color=lm.GRAY, fontsize=7)
fig.canvas.draw()


def online(x, args, text, col):
    y = nfit(*args, x)
    p1 = ax2.transData.transform((x, y)); p2 = ax2.transData.transform((x * 1.5, nfit(*args, x * 1.5)))
    ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    ax2.text(x, y, text, color=col, fontsize=7.2, rotation=ang, rotation_mode="anchor",
             ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.4))


leg = ax2.legend(loc="lower left", bbox_to_anchor=(0, 0.07), fontsize=7, frameon=False, handlelength=1.6,
                 labelspacing=0.25, borderaxespad=0.3)
for t, l in zip(leg.get_texts(), leg.get_lines()):
    t.set_color(l.get_color())
lm.save(fig, __file__, "ch07_kvbudget")
