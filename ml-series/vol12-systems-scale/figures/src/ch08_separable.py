"""Chapter 8, Section 6: depthwise separable convolution on the roofline.

One layer with 3x3 filters, C_in = C_out = 256 channels, on a 56 x 56
feature map, 16-bit numbers, A100 roofline (312 TFLOP/s, 2.0 TB/s).
Each layer is costed as max(FLOPs / P, bytes / bandwidth), reading its
input, its weights and writing its output once (ideal caching).
  standard   3x3 conv                      2*9*Cin*Cout FLOPs per pixel
  separable  depthwise 3x3 (2*9*Cin) then pointwise 1x1 (2*Cin*Cout),
             as two kernels: the intermediate map goes to HBM and back
  fused      the same two steps in one kernel: the intermediate map never
             leaves the chip (kernel fusion, Chapter 2)
(a) FLOPs and (b) idealised time, both relative to the standard layer.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BW, k, C, HW, b = 312e12, 2.0e12, 3, 256, 56 * 56, 2
act = b * C * HW                                  # bytes of one feature map


def layer(flops, bytes_):
    t_c, t_m = flops / P, bytes_ / BW
    return flops, max(t_c, t_m), flops / bytes_


std = layer(2 * k * k * C * C * HW, 2 * act + b * k * k * C * C)
dw = layer(2 * k * k * C * HW, 2 * act + b * k * k * C)
pw = layer(2 * C * C * HW, 2 * act + b * C * C)
fused = layer(dw[0] + pw[0], 2 * act + b * (k * k * C + C * C))
for n, L in [("standard", std), ("depthwise", dw), ("pointwise", pw), ("fused", fused)]:
    print(f"{n:10s} GFLOP {L[0]/1e9:.3f}  time {L[1]*1e6:.2f} us  intensity {L[2]:.1f} FLOP/B")
print("FLOP ratio", std[0] / (dw[0] + pw[0]), "time ratio unfused", std[1] / (dw[1] + pw[1]),
      "fused", std[1] / fused[1])

fig, (a1, a2) = lm.figure("text", aspect=0.45, ncols=2, gridspec_kw=dict(wspace=0.45))
x = np.arange(3)
names = ["standard", "separable", "separable,\nfused"]
for ax, idx, title in [(a1, 0, "(a) FLOPs"), (a2, 1, "(b) time on an A100 (roofline)")]:
    s = std[idx]
    ax.bar(0, 1, 0.6, color=lm.GRAY)
    ax.bar(1, dw[idx] / s, 0.6, color=lm.CORAL)
    ax.bar(1, pw[idx] / s, 0.6, bottom=dw[idx] / s, color=lm.ACCENT)
    if idx == 0:
        ax.bar(2, dw[idx] / s, 0.6, color=lm.CORAL)
        ax.bar(2, pw[idx] / s, 0.6, bottom=dw[idx] / s, color=lm.ACCENT)
        tot = (dw[0] + pw[0]) / s
    else:
        ax.bar(2, fused[1] / s, 0.6, color=lm.PURPLE)
        tot = None
    vals = [1, (dw[idx] + pw[idx]) / s, (dw[0] + pw[0]) / s if idx == 0 else fused[1] / s]
    for xi, v_ in zip(x, vals):
        ax.text(xi, v_ + 0.03, f"{v_:.2f}", ha="center", fontsize=7.5, color=lm.INK)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.5, 1])
    ax.set_title(title, fontsize=8.5)
a1.set_ylabel("relative to a\nstandard 3$\\times$3 layer")
lm.annotate(a2, "depthwise: almost\nhalf the time", xy=(1.18, 0.07), xytext=(1.35, 0.52), color=lm.CORAL)
lm.annotate(a1, "depthwise:\n0.4% of FLOPs", xy=(1.0, 0.01), xytext=(0.95, 0.42), color=lm.CORAL)
lm.save(fig, __file__, "ch08_separable")
