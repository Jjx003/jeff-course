"""Chapter 2: the roofline model.

Attainable performance = min(P, I * B) for a kernel of arithmetic intensity
I (FLOPs per byte of off-chip memory traffic).  Published peaks (dense, SXM):
  A100 80GB: 312 TFLOP/s bf16 tensor core, 19.5 TFLOP/s FP32 (non-tensor),
             2,039 GB/s HBM2e (we round to 2.0 TB/s, as Vol. 8 did)
  H100:      989 TFLOP/s bf16 tensor core, 3.35 TB/s HBM3
Operation intensities are computed for bf16 tensors (2 bytes per number):
see the chapter text for the FLOP and byte counts.

Produces ch02_roofline.pdf (linear vs log axes), ch02_ops.pdf (operations
placed on the A100/H100 rooflines) and ch02_ceilings.pdf (several roofs).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
PA, BA = 312e12, 2.0e12
PH, BH = 989e12, 3.35e12
PF32 = 19.5e12
T = 1e12


def roof(I, P, B):
    return np.minimum(P, I * B)


def slope_text(ax, x, y, text, **kw):
    """Write text along the memory roof (slope 1 in log-log) at data (x, y)."""
    fig = ax.figure
    fig.canvas.draw()
    p1 = ax.transData.transform((x, y))
    p2 = ax.transData.transform((x * 10, y * 10))
    ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    ax.text(x, y, text, rotation=ang, rotation_mode="anchor", **kw)


def imm(M, K, N, by=2):
    return 2 * M * K * N / (by * (M * K + K * N + M * N))


# ---------------------------------------------------------------- (1) lin vs log
fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.25),
                             gridspec_kw=dict(wspace=0.38))
I = np.linspace(0, 600, 800)
ax.fill_between(I, 0, roof(I, PA, BA) / T, color=lm.GRAY, alpha=0.10, lw=0)
ax.plot(I, roof(I, PA, BA) / T, color=lm.INK, lw=1.8)
ax.set_xlim(0, 600); ax.set_ylim(0, 360)
ax.set_xlabel("arithmetic intensity (FLOP/byte)")
ax.set_ylabel("attainable TFLOP/s")
ax.set_title("(a) linear axes", loc="left", fontsize=8.5, pad=3)
ax.plot([0.25, 2.5], [0.5, 5], "o", ms=3, color=lm.CORAL, zorder=5)
lm.annotate(ax, "ReLU, GELU,\nLayerNorm...\nall squashed here", (4, 8), (230, 120),
            color=lm.CORAL)
ax.plot([156], [312], "o", ms=3.5, color=lm.INK)
ax.text(170, 325, "ridge (156, 312)", fontsize=7.5, va="bottom")

Il = np.logspace(-1.3, 4, 600)
bx.fill_between(Il, 1e-2, roof(Il, PA, BA) / T, color=lm.GRAY, alpha=0.10, lw=0)
bx.plot(Il, roof(Il, PA, BA) / T, color=lm.INK, lw=1.8)
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xlim(0.05, 1e4); bx.set_ylim(0.08, 800)
bx.set_xlabel("arithmetic intensity (FLOP/byte)")
bx.set_title("(b) log--log axes", loc="left", fontsize=8.5, pad=3)
bx.plot([0.25, 2, 2.5], [0.5, 4, 5], "o", ms=3, color=lm.CORAL, zorder=5)
bx.plot([1365], [312], "o", ms=3, color=lm.BLUE, zorder=5)
bx.text(0.34, 0.4, "ReLU", fontsize=7, color=lm.CORAL, ha="left", va="center")
bx.text(3.3, 2.6, "LN, GELU", fontsize=7, color=lm.CORAL, ha="left", va="center")
bx.text(1365, 450, "matmul", fontsize=7, color=lm.BLUE, ha="center", va="bottom")
bx.plot([156], [312], "o", ms=3.5, color=lm.INK)
bx.text(4, 0.6, "slope 1:\nmemory-\nbound", fontsize=7.3, color=lm.CORAL, va="top")
bx.text(1200, 150, "flat: compute-\nbound", fontsize=7.3, color=lm.BLUE, ha="center",
        va="top")
bx.set_xticks([0.1, 1, 10, 100, 1000, 10000])
bx.set_xticklabels(["0.1", "1", "10", "100", "$10^3$", "$10^4$"])
bx.set_yticks([0.1, 1, 10, 100])
bx.set_yticklabels(["0.1", "1", "10", "100"])
bx.minorticks_off()
lm.save(fig, __file__, "ch02_roofline")

# ---------------------------------------------------------------- (2) operations
ops = [  # name, intensity, label position (x factor, y factor), ha
    ("residual add", 1 / 6, (1.0, 0.45), "center"),
    ("ReLU", 0.25, (1.2, 0.55), "left"),
    ("softmax, LayerNorm, GELU", 1.25, (1.25, 0.42), "left"),
    (None, 2.0, None, None),
    (None, 2.5, None, None),
    (None, imm(1, 4096, 4096), None, None),          # labelled with an arrow below
    (None, imm(64, 4096, 4096), None, None),
    (None, imm(2048, 128, 2048), None, None),
    ("matmul\n$n=1024$", imm(1024, 1024, 1024), (1.0, 0.55), "center"),
    ("matmul\n$n=4096$", imm(4096, 4096, 4096), (1.0, 0.55), "center"),
]
fig, ax = lm.figure("wide", aspect=0.52)
Il = np.logspace(-1.2, 4.2, 600)
ax.plot(Il, roof(Il, PH, BH) / T, color=lm.GRAY, lw=1.2, ls=(0, (4, 2)))
ax.plot(Il, roof(Il, PA, BA) / T, color=lm.INK, lw=1.8)
ax.text(1.4e4, 989 * 1.15, "H100: 989 TFLOP/s, 3.35 TB/s", fontsize=7.6, color=lm.GRAY,
        ha="right", va="bottom")
ax.text(1.4e4, 312 * 1.15, "A100: 312 TFLOP/s, 2 TB/s", fontsize=7.6, color=lm.INK,
        ha="right", va="bottom")
ax.plot([156], [312], "o", ms=3.5, color=lm.INK)
ax.plot([295], [989], "o", ms=3.5, color=lm.GRAY)
for xr, yr, c in [(156, 312, lm.INK), (295, 989, lm.GRAY)]:
    ax.plot([xr, xr], [0.1, yr], color=c, lw=0.6, ls=":")
    ax.text(xr * 1.06, 0.13, f"{xr}", fontsize=7, color=c, ha="left", va="bottom")
ax.text(225, 0.21, "ridge points", fontsize=7, color=lm.INK, ha="center", va="bottom")
for name, I0, pos, ha in ops:
    y = roof(I0, PA, BA) / T
    col = lm.CORAL if I0 < 156 else lm.BLUE
    ax.plot([I0], [y], "o", ms=4.4, color=col, zorder=5, mec="white", mew=0.6)
    if name:
        ax.text(I0 * pos[0], y * pos[1], name, fontsize=7.1, color=col, ha=ha,
                va="center", linespacing=0.95)
I256 = imm(256, 256, 256)
ax.plot([I256], [roof(I256, PA, BA) / T], "o", ms=4.4, color=lm.CORAL, zorder=5,
        mec="white", mew=0.6)
arrow = dict(arrowstyle="-|>", color=lm.CORAL, lw=0.7, shrinkA=1, shrinkB=3)
for txt, I0, xytext, ha, rad in [
        ("matrix--vector\n(one token, $4096\\times4096$)", imm(1, 4096, 4096),
         (0.2, 9.0), "center", -0.2),
        ("linear layer,\n64 tokens", imm(64, 4096, 4096), (12, 420), "center", -0.25),
        ("matmul $n=256$", I256, (25, 12), "center", 0.2),
        ("attention $QK^{\\mathsf{T}}$\n(one head, 2048 tokens)", imm(2048, 128, 2048),
         (420, 45), "left", -0.25)]:
    y0 = roof(I0, PA, BA) / T
    ax.annotate(txt, xy=(I0, y0), xytext=xytext, color=lm.CORAL, fontsize=7.1,
                ha=ha, va="center", linespacing=0.95,
                arrowprops=dict(arrow, connectionstyle=f"arc3,rad={rad}"))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.07, 1.6e4); ax.set_ylim(0.1, 3000)
ax.set_xlabel("arithmetic intensity $I$ (FLOP per byte of memory traffic)")
ax.set_ylabel("attainable TFLOP/s")
ax.set_xticks([0.1, 1, 10, 100, 1000, 10000])
ax.set_xticklabels(["0.1", "1", "10", "100", "1000", "10000"])
ax.set_yticks([0.1, 1, 10, 100, 1000])
ax.set_yticklabels(["0.1", "1", "10", "100", "1000"])
ax.minorticks_off()
ax.text(0.09, 1500, "memory-bound", fontsize=8.5, color=lm.CORAL, style="italic")
ax.text(3000, 6, "compute-bound", fontsize=8.5, color=lm.BLUE, style="italic",
        ha="center")
lm.save(fig, __file__, "ch02_ops")

# ---------------------------------------------------------------- (3) ceilings
fig, ax = lm.figure("text", aspect=0.66)
Il = np.logspace(-1, 4, 600)
ax.plot(Il, roof(Il, PA, BA) / T, color=lm.INK, lw=1.8)
ax.plot(Il, roof(Il, PF32, BA) / T, color=lm.INK, lw=1.2, ls=(0, (4, 2)))
ax.text(9000, 312 * 1.12, "bf16 tensor cores: 312", fontsize=7.6, ha="right", va="bottom")
ax.text(9000, 19.5 * 1.12, "FP32 ordinary cores: 19.5", fontsize=7.6, ha="right",
        va="bottom")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.1, 1e4); ax.set_ylim(0.15, 900)
slope_text(ax, 0.3, 0.6 * 1.45, "HBM bandwidth: 2 TB/s", fontsize=7.6)
k = (3.0, 0.8)   # a hypothetical kernel
ax.plot([k[0]], [k[1]], "o", ms=5.5, color=lm.PURPLE, zorder=5, mec="white", mew=0.6)
ax.text(k[0] * 0.92, k[1] * 0.68, "your kernel", fontsize=7.4, color=lm.PURPLE,
        va="top", ha="center")
ax.annotate("", xy=(k[0], 5.2), xytext=k,
            arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=1.1, shrinkA=4, shrinkB=1))
ax.text(k[0] * 1.15, 2.2, "up: waste less\n(better kernel)", fontsize=7.3,
        color=lm.GREEN, ha="left", va="center")
ax.annotate("", xy=(k[0] * 12, k[1]), xytext=k,
            arrowprops=dict(arrowstyle="-|>", color=lm.GOLD, lw=1.1, shrinkA=4, shrinkB=1))
ax.text(k[0] * 2.7, k[1] * 0.78, "right: move fewer bytes\n(fuse, batch, fewer bits)",
        fontsize=7.3, color=lm.WARN, ha="left", va="top")
ax.plot([156], [312], "o", ms=3, color=lm.INK)
ax.plot([9.75], [19.5], "o", ms=3, color=lm.INK)
ax.text(9.75 * 0.85, 19.5 * 1.1, "ridge 9.75", fontsize=7, va="bottom", ha="right")
ax.text(156 * 0.85, 312 * 1.1, "ridge 156", fontsize=7, va="bottom", ha="right")
ax.set_xticks([0.1, 1, 10, 100, 1000, 10000])
ax.set_xticklabels(["0.1", "1", "10", "100", "1000", "10000"])
ax.set_yticks([1, 10, 100])
ax.set_yticklabels(["1", "10", "100"])
ax.minorticks_off()
ax.set_xlabel("arithmetic intensity (FLOP/byte)")
ax.set_ylabel("attainable TFLOP/s")
lm.save(fig, __file__, "ch02_ceilings")
