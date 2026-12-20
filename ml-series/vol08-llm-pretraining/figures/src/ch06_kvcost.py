"""Chapter 6: what the KV cache saves and what it costs.

Model shape: the published LLaMA-7B configuration (L = 32 layers,
d_model = 4096, 6.7e9 parameters, 16-bit numbers), standard multi-head
attention.
(a) Forward FLOPs to produce token number t, without a cache (re-run the
    whole prefix: 2N t + 2 L d t^2) and with one (2N + 4 L d t).
(b) Memory for the KV cache, 2 * L * d_model * 2 bytes per token per
    sequence, against context length, for several batch sizes, next to
    the memory taken by the weights and an 80 GB accelerator.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
N, L, d, B16 = 6.7e9, 32, 4096, 2
kv_tok = 2 * L * d * B16
print("KV bytes per token", kv_tok, kv_tok / 2**20, "MiB")
print("weights GB", N * B16 / 1e9)

t = np.arange(1, 4097)
no_cache = 2 * N * t + 2 * L * d * t**2
cache = 2 * N + 4 * L * d * t
print("ratio at t=1000", no_cache[999] / cache[999], " t=4096", no_cache[-1] / cache[-1])
print("total over 1000 tokens", no_cache[:1000].sum() / cache[:1000].sum())

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), gridspec_kw=dict(wspace=0.33))
ax = axs[0]
ax.plot(t, no_cache, color=lm.CORAL)
ax.plot(t, cache, color=A)
ax.set_yscale("log")
ax.set_xlim(0, 4096)
ax.set_ylim(5e9, 1e15)
ax.set_xticks([0, 1024, 2048, 3072, 4096])
ax.text(2300, 1.4e14, "no cache: re-read the\nwhole prefix every step", color=lm.CORAL, fontsize=7.2,
        ha="center")
ax.text(1500, 4e10, "KV cache: only the new token", color=A, fontsize=7.2, ha="center")
ax.annotate("", (3000, cache[2999] * 1.3), (3000, no_cache[2999] / 1.3),
            arrowprops=dict(arrowstyle="<->", color="#666666", lw=0.8))
ax.text(3080, np.sqrt(cache[2999] * no_cache[2999]), f"{no_cache[2999] / cache[2999]:,.0f}\u00d7",
        fontsize=7.2, color="#444444", va="center")
ax.set_xlabel("position $t$ of the token being generated", labelpad=1)
ax.set_ylabel("FLOPs for that one token", labelpad=2)
ax.set_title("(a) compute per generated token", fontsize=8.5, loc="left")

ax = axs[1]
n = np.linspace(0, 8192, 200)
for b, col in [(1, lm.BLUE), (8, A), (32, lm.CORAL)]:
    ax.plot(n, b * n * kv_tok / 1e9, color=col)
    yy = b * 8192 * kv_tok / 1e9
    if yy < 95:
        ax.text(8192 * 1.01, yy, f"batch {b}", color=col, fontsize=7.2, va="center")
    else:
        x_at = 95e9 / (b * kv_tok)
        ax.text(x_at * 0.9, 90, f"batch {b}", color=col, fontsize=7.2, va="top", ha="right")
ax.axhline(N * B16 / 1e9, color=lm.GRAY, lw=1.0, ls="--")
ax.text(8100, N * B16 / 1e9 - 1.2, "the weights: 13.4 GB", color="#666666", fontsize=7,
        ha="right", va="top")
ax.axhline(80, color=lm.INK, lw=0.8, ls=":")
ax.text(150, 81.5, "an 80 GB accelerator", color=lm.INK, fontsize=7)
ax.set_xlim(0, 8192)
ax.set_ylim(0, 95)
ax.set_xticks([0, 2048, 4096, 6144, 8192])
ax.set_xlabel("context length (tokens)", labelpad=1)
ax.set_ylabel("KV cache memory (GB)", labelpad=2)
ax.set_title("(b) memory for the cache", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_kvcost")
