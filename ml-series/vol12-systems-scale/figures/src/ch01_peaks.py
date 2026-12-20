"""Chapter 1: peak arithmetic vs. memory bandwidth, four NVIDIA GPUs.

Published peak figures (manufacturer specifications; dense, i.e. without the
2:4 structured-sparsity bonus; SXM versions of the datacenter parts):
  GTX 580 (2010, AlexNet's GPU): FP32 1.58 TFLOP/s, 192.4 GB/s, no tensor cores
  V100 (2017):  FP32 15.7, FP16 tensor 125 TFLOP/s, HBM2 900 GB/s
  A100 40GB (2020): FP32 19.5, BF16/FP16 tensor 312 TFLOP/s, HBM2 1555 GB/s
  H100 (2022):  FP32 67, BF16/FP16 tensor 989 TFLOP/s, HBM3 3350 GB/s
Peaks are upper bounds: real programs reach a fraction of them.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
GPUS = ["GTX 580\n2010", "V100\n2017", "A100\n2020", "H100\n2022"]
FP32 = np.array([1.581, 15.7, 19.5, 67.0])           # TFLOP/s
TC16 = np.array([np.nan, 125.0, 312.0, 989.0])       # TFLOP/s, 16-bit tensor cores
BW = np.array([192.4, 900.0, 1555.0, 3350.0])        # GB/s
best = np.where(np.isnan(TC16), FP32, TC16)
ratio = best * 1e12 / (BW * 1e9)                     # FLOPs per byte fetched

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.55),
                             gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.42))
x = np.arange(4)
w = 0.36
ax.bar(x - w / 2, FP32, width=w, color=lm.BLUE, zorder=3)
ax.bar(x + w / 2, np.nan_to_num(TC16), width=w, color=lm.CORAL, zorder=3)
for xi, v in zip(x, FP32):
    ax.text(xi - w / 2, v * 1.15, f"{v:.3g}", ha="center", va="bottom", fontsize=6.8,
            color=lm.BLUE, rotation=90)
for xi, v in zip(x, TC16):
    if not np.isnan(v):
        ax.text(xi + w / 2, v * 1.15, f"{v:g}", ha="center", va="bottom", fontsize=6.8,
                color=lm.CORAL, rotation=90)
ax.text(0 + w / 2, 1.3, "none", ha="center", va="bottom", fontsize=6.8, color="#999999",
        rotation=90)
ax.set_yscale("log")
ax.set_ylim(0.8, 9000)
ax.set_xticks(x)
ax.set_xticklabels(GPUS, fontsize=7.5)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("peak TFLOP/s (log scale)")
ax.set_yticks([1, 10, 100, 1000])
ax.set_yticklabels(["1", "10", "100", "1000"])
ax.minorticks_off()
ax.text(-0.45, 4200, "ordinary FP32 cores", color=lm.BLUE, fontsize=7.5, va="center")
ax.text(-0.45, 2000, "16-bit tensor cores", color=lm.CORAL, fontsize=7.5, va="center")
ax.set_title("(a) arithmetic", loc="left", fontsize=8.3, pad=3)

bx.bar(x, ratio, width=0.55, color=lm.ACCENT, alpha=0.85, zorder=3)
for xi, r in zip(x, ratio):
    bx.text(xi, r + 6, f"{r:.0f}", ha="center", va="bottom", fontsize=7.6, color=lm.ACCENT)
bx.set_xticks(x)
bx.set_xticklabels(["GTX\n580", "V100", "A100", "H100"], fontsize=7.5)
bx.tick_params(axis="x", length=0)
bx.set_ylim(0, 340)
bx.set_ylabel("FLOPs per byte from memory")
bx.set_title("(b) arithmetic $\\div$ bandwidth", loc="left", fontsize=8.3, pad=3)
lm.save(fig, __file__, "ch01_peaks")
print("ratios", np.round(ratio, 1), "TC/FP32", np.round(TC16 / FP32, 1))
