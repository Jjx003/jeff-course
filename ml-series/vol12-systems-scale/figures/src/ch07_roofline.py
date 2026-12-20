"""Chapter 7, Section 2: prefill and decode on the roofline.

(a) The A100 roofline (312 TFLOP/s bf16, 2.0 TB/s) with the operations of
    serving placed at their arithmetic intensity (bf16, ideal traffic):
    a 4096 x 4096 linear layer fed M tokens has I = M*K*N/(MK + KN + MN);
    decode attention reads a sequence's own cache, I = g (query heads per
    KV head); prefill of a 1,000-token prompt.
(b) The intensity of a whole decode step against batch size B for the
    LLaMA-7B shape: (2NB + 4LcdB) / (2N + B c k). It saturates at
    (2N + 4Lcd)/(c k) because every sequence brings its own cache.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BETA = 312e12, 2.0e12
RIDGE = P / BETA
N, L, D = 6.7e9, 32, 4096
K_MHA = 2 * L * D * 2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                               gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.3))

# (a) roofline
I = np.logspace(-0.3, 4, 300)
perf = np.minimum(P, I * BETA) / 1e12
ax1.fill_between(I, 0.1, perf, color=lm.ACCENT, alpha=0.07, lw=0)
ax1.plot(I, perf, color=lm.ACCENT, lw=1.8)
ax1.axvline(RIDGE, color=lm.GRAY, lw=0.7, ls=":")
ax1.text(RIDGE * 1.1, 0.75, "ridge\n156", color=lm.GRAY, fontsize=7.5)


def imm(M, K=4096, Nn=4096):
    return M * K * Nn / (M * K + K * Nn + M * Nn)


def pt(i, label, col, dx=1.25, dy=1.0, ha="left", va="center"):
    y = min(P, i * BETA) / 1e12
    ax1.plot(i, y, "o", color=col, ms=5, zorder=5, mec="white", mew=0.6)
    ax1.text(i * dx, y * dy, label, color=col, fontsize=7.4, ha=ha, va=va)


ax1.plot(1.0, 2.0, "D", color=lm.PURPLE, ms=8, zorder=4, mec="white", mew=0.6)
pt(imm(1), "decode, $B=1$:\nthe linear layers\nand MHA attention", lm.INK, dx=1.6, dy=0.9, va="center")
ax1.plot(1.0, 2.0, "o", color=lm.CORAL, ms=4.5, zorder=6, mec="white", mew=0.5)
ax1.plot(4.0, 8.0, "D", color=lm.PURPLE, ms=6, zorder=5, mec="white", mew=0.6)
ax1.text(5.5, 6.5, "decode attention,\n8 KV heads ($g=4$)", color=lm.PURPLE, fontsize=7.4, va="center")
pt(imm(16), "linear, $B=16$", lm.CORAL, dx=0.75, dy=1.0, ha="right")
pt(imm(64), "$B=64$", lm.CORAL, dx=0.75, dy=1.0, ha="right")
pt(imm(256), "$B=256$", lm.CORAL, dx=1.0, dy=1.35, ha="center", va="bottom")
pt(imm(1000), "prefill,\n1,000 tokens", lm.GREEN, dx=1.0, dy=0.62, ha="center", va="top")
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlim(0.5, 1e4); ax1.set_ylim(0.6, 800)
ax1.set_xlabel("arithmetic intensity (FLOP/byte)")
ax1.set_ylabel("attainable TFLOP/s")
ax1.set_title("(a) the operations of serving", loc="left", fontsize=8.5)

# (b) whole-step intensity vs B
B = np.logspace(0, 4, 300)
cfgs = [("MHA, $c=2048$", 2048, K_MHA, lm.CORAL),
        ("8 KV heads, $c=2048$", 2048, K_MHA / 4, lm.PURPLE),
        ("8 KV heads, $c=512$", 512, K_MHA / 4, lm.GREEN)]
pos = {"MHA": 1 / 1.35, "8 KV heads, $c=2048$": 1 / 1.35, "8 KV heads, $c=512$": 1.13}
for name, c, k, col in cfgs:
    Is = (2 * N * B + 4 * L * c * D * B) / (2 * N + B * c * k)
    ax2.plot(B, Is, color=col, lw=1.7)
    lim = (2 * N + 4 * L * c * D) / (c * k)
    ax2.axhline(lim, color=col, lw=0.6, ls="--", alpha=0.7)
    f = 1 / 1.4 if name.startswith("MHA") else 1.13
    lab = f"{lim:.1f}" if lim < 20 else f"{lim:.0f}"
    ax2.text(9e3, lim * f, f"{name}: limit {lab}", color=col, fontsize=7.3,
             ha="right", va="center")
ax2.axhline(RIDGE, color=lm.GRAY, lw=0.9, ls=":")
ax2.text(1.15, RIDGE / 1.35, "A100 ridge, 156", color=lm.GRAY, fontsize=7.5, va="center")
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlim(1, 1e4); ax2.set_ylim(0.7, 400)
ax2.set_xlabel("batch size $B$ (sequences)")
ax2.set_ylabel("intensity of a decode step")
ax2.set_title("(b) batching meets the cache", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_roofline")
