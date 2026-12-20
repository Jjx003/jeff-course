"""Chapter 5, Section 2: overlapping the gradient all-reduce with backward.

Model: N = 7e9 parameters, L = 32 layers, A100 compute at its 312 TFLOP/s
peak (forward 2NT/P, backward 4NT/P for T tokens per GPU per step).
Gradients in bf16 (2N bytes) are all-reduced by a ring over p = 64 GPUs
with B = 25 GB/s per GPU (one HDR InfiniBand NIC): 2(p-1)/p * 2N / B.
Buckets: 8 buckets of 4 layers, each all-reduced as soon as its gradients
are ready (and the previous bucket's all-reduce has finished).
Figure 2: fraction of the step spent on useful compute against T, with
overlap: 6T / (2T + max(4T, 4 P/B) ) (bucket tail ignored).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
from matplotlib.patches import Rectangle

lm.setup(accent="424949")
N, P, B, p, nb = 7e9, 312e12, 25e9, 64, 8
comm = 2 * (p - 1) / p * 2 * N / B

def schedule(T, overlap):
    f, b = 2 * N * T / P, 4 * N * T / P
    comp = [("fwd", 0, f), ("bwd", f, f + b)]
    comms, end = [], (f + b if not overlap else 0)
    for k in range(nb):
        ready = f + (k + 1) * b / nb if overlap else f + b
        start = max(ready, end)
        comms.append((start, start + comm / nb)); end = start + comm / nb
    return comp, comms, max(f + b, end)

rows = [("(a) $T$ = 8,192 tokens/GPU, no overlap", 8192, False),
        ("(b) $T$ = 8,192 tokens/GPU, overlapped", 8192, True),
        ("(c) $T$ = 32,768 tokens/GPU, overlapped", 32768, True)]
fig, ax = lm.figure("wide", aspect=0.40)
h, gap = 0.32, 0.18
ytick, ylab = [], []
for r, (lab, T, ov) in enumerate(rows):
    y0 = (len(rows) - 1 - r) * (2 * h + gap + 0.38)
    comp, comms, total = schedule(T, ov)
    for name, a, b in comp:
        c = lm.BLUE if name == "fwd" else lm.GREEN
        ax.add_patch(Rectangle((a, y0 + h), b - a, h * 0.92, fc=c, ec="white", lw=0.6))
        word = ("forward" if b - a > 0.6 else "fwd") if name == "fwd" else "backward"
        ax.text((a + b) / 2, y0 + h + h * 0.46, word,
                ha="center", va="center", fontsize=7.2, color="white")
    for k, (a, b) in enumerate(comms):
        ax.add_patch(Rectangle((a, y0), b - a, h * 0.92, fc=lm.CORAL, ec="white" if ov else lm.CORAL, lw=0.6))
    ax.text(comms[0][0] + (comms[-1][1] - comms[0][0]) / 2 if not ov else comms[-1][1] + 0.05,
            y0 + h * 0.46, "all-reduce" if not ov else "", ha="center", va="center",
            fontsize=7.2, color="white")
    useful = 6 * N * T / P
    ax.text(total + 0.06, y0 + h * 0.95, f"{total:.2f} s\n{useful / total:.0%} computing",
            va="center", ha="left", fontsize=7.4, color=lm.INK)
    ax.text(0, y0 + 2 * h + 0.07, lab, fontsize=7.8, color=lm.INK, va="bottom")
    ax.text(-0.04, y0 + h * 1.46, "compute", ha="right", va="center", fontsize=6.8, color="#666666")
    ax.text(-0.04, y0 + h * 0.46, "network", ha="right", va="center", fontsize=6.8, color="#666666")
ax.set_xlim(-0.45, 5.4); ax.set_ylim(-0.1, 3 * (2 * h + gap + 0.38) - 0.1)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xticks(range(0, 6)); ax.set_xlabel("time within one training step (s)")
ax.spines["bottom"].set_bounds(0, 5)
lm.save(fig, __file__, "ch05_overlap")

# ---- figure 2: the data-parallel "communication roofline" ----
fig, ax = lm.figure("text", aspect=0.62)
T = np.logspace(2.7, 5.3, 300)
for name, Pk, Bk, c, yl in [("A100, NVLink (300 GB/s)", 312e12, 300e9, lm.GREEN, 0.0),
                            ("A100, InfiniBand (25 GB/s)", 312e12, 25e9, lm.ACCENT, 0.0),
                            ("H100, InfiniBand (50 GB/s)", 989e12, 50e9, lm.CORAL, 0.0)]:
    eff = 6 * T / (2 * T + np.maximum(4 * T, 4 * Pk / Bk))
    ax.plot(T, eff, color=c)
    ts = Pk / Bk
    ax.plot([ts], [1.0], "o", color=c, ms=4, zorder=5)
    ax.axvline(ts, color=c, lw=0.5, ls=":", ymax=0.93)
eff_no = 6 * T / (6 * T + 4 * 312e12 / 25e9)
ax.plot(T, eff_no, color=lm.ACCENT, lw=1.1, ls="--")
ax.text(9.0e4, 0.70, "A100 + IB,\nno overlap", fontsize=7.4, color=lm.ACCENT, ha="center")
ax.text(1040 * 1.07, 1.035, "1,040", fontsize=7.2, color=lm.GREEN, ha="left")
ax.text(7.0e2, 1.12, "ridge points $T^\\star = P/B$:", fontsize=7.4, color="#555555", ha="left")
ax.text(12480 / 1.07, 1.035, "12,480", fontsize=7.2, color=lm.ACCENT, ha="right")
ax.text(19780 * 1.07, 1.035, "19,780", fontsize=7.2, color=lm.CORAL, ha="left")
ax.text(1.6e3, 0.86, "NVLink", fontsize=7.6, color=lm.GREEN)
lm.annotate(ax, "A100 + IB", (5000, 0.5), (1.3e3, 0.6), color=lm.ACCENT)
lm.annotate(ax, "H100 + IB", (11000, 0.62), (3.0e4, 0.25), color=lm.CORAL)
ax.set_xscale("log")
ax.set_xlim(T[0], T[-1]); ax.set_ylim(0, 1.2)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("tokens per GPU per step, $T$")
ax.set_ylabel("fraction of step spent computing")
lm.save(fig, __file__, "ch05_dproof")
for T_ in (8192, 32768):
    print(T_, schedule(T_, False)[2], schedule(T_, True)[2], comm)
