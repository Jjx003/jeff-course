"""Chapter 2 (opening): arithmetic time vs. memory time for two operations.

Idealised roofline estimates on an accelerator with the A100's published
peaks (312 TFLOP/s for 16-bit tensor-core matmul, about 2 TB/s of HBM
bandwidth); all tensors in bf16 (2 bytes per number).
  (a) C = A B with A, B, C all 4096 x 4096: W = 2 n^3, Q = 3 n^2 * 2 bytes.
  (b) GELU applied to one 4096 x 4096 tensor: ~10 FLOPs per element,
      read 2 bytes + write 2 bytes per element.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BW = 312e12, 2.0e12
n = 4096
cases = [
    ("(a) multiply two 4096$\\times$4096 matrices", 2 * n**3, 3 * n * n * 2),
    ("(b) apply GELU to one 4096$\\times$4096 matrix", 10 * n * n, 4 * n * n),
]

fig, axes = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 2.45),
                         gridspec_kw=dict(hspace=1.05))
for ax, (title, W, Q) in zip(axes, cases):
    tc, tm = W / P * 1e6, Q / BW * 1e6          # microseconds
    total = max(tc, tm)
    ax.barh([1], [tc], height=0.55, color=lm.BLUE, zorder=3)
    ax.barh([0], [tm], height=0.55, color=lm.CORAL, zorder=3)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["arithmetic", "memory traffic"], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, total * 1.32)
    ax.axvline(total, color=lm.INK, lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax.set_title(title, loc="left", fontsize=8.5, pad=4)
    ax.spines["left"].set_visible(False)
    fl = f"{W/1e9:.3g} GFLOP" if W > 1e9 else f"{W/1e6:.0f} MFLOP"
    lab_c = f"{tc:.0f} $\\mu$s  ({fl})" if tc > 1 else f"{tc:.1f} $\\mu$s  ({fl})"
    lab_m = f"{tm:.0f} $\\mu$s  ({Q/1e6:.0f} MB)"
    ax.text(tc + total * 0.015, 1, lab_c, va="center", fontsize=7.6, color=lm.BLUE)
    ax.text(tm + total * 0.015, 0, lab_m, va="center", fontsize=7.6, color=lm.CORAL)
    ax.text(total * 1.012, 1.62, "time taken", fontsize=7.4, color=lm.INK, va="bottom",
            ha="center")
    ax.set_xlabel("microseconds", fontsize=8, labelpad=1)
lm.save(fig, __file__, "ch02_twotimes")
