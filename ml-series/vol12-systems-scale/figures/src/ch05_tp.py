"""Chapter 5, Section 4: the cost of tensor parallelism.

Per Transformer layer and per GPU, the forward pass does 24 b s d^2 / t
FLOPs of matrix products and two ring all-reduces of 2 b s d bytes (bf16),
i.e. 8 b s d (t-1)/t bytes sent per GPU. Intensity I = 3d/(t-1) FLOP/byte.
Communication time / compute time = (P/B) / I, with A100 P = 312 TFLOP/s
and B = 300 GB/s (NVLink) or 25 GB/s (InfiniBand), both at peak.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="424949")
P = 312e12
t = np.array([2, 4, 8, 16, 32, 64])
ds = [(4096, lm.GOLD), (8192, lm.CORAL), (16384, lm.ACCENT)]
fig, axes = lm.figure("wide", aspect=0.38, ncols=2, sharey=True)
fig.subplots_adjust(wspace=0.12)
for ax, (title, B) in zip(axes, [("(a) over NVLink, 300 GB/s", 300e9),
                                 ("(b) over InfiniBand, 25 GB/s", 25e9)]):
    ax.axhspan(1, 1000, color=lm.CORAL, alpha=0.07, lw=0)
    ax.axhline(1, color=lm.CORAL, lw=0.7, ls="--")
    for d, c in ds:
        r = (P / B) * (t - 1) / (3 * d)
        ax.plot(t, r, "-o", color=c, ms=3.2, lw=1.6)
        ax.text(t[-1] * 1.12, r[-1], f"$d$ = {d:,}", fontsize=7.2, color=c, va="center")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(t); ax.set_xticklabels([str(x) for x in t])
    ax.set_xlim(1.7, 220); ax.set_ylim(0.01, 250)
    ax.set_xlabel("tensor-parallel degree $t$")
    ax.set_title(title, loc="left")
    ax.text(1.85, 110, "communication slower\nthan computation", fontsize=7.2,
            color=lm.CORAL, va="center")
axes[0].axvline(8, color=lm.GRAY, lw=0.7, ls=":", ymax=0.76)
axes[0].text(8 * 0.92, 0.013, "one server\n(8 GPUs)", ha="right", fontsize=7, color="#666666")
axes[0].set_ylabel("communication time / compute time")
axes[0].set_yticks([0.01, 0.1, 1, 10, 100]); axes[0].set_yticklabels(["0.01", "0.1", "1", "10", "100"])
lm.save(fig, __file__, "ch05_tp")
for d, _ in ds:
    print(d, [(int(x), round(1040 * (x - 1) / (3 * d), 3), round(12480 * (x - 1) / (3 * d), 2)) for x in t])
