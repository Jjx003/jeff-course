"""Chapter 3: running sums that stall (ch03_stagnation.pdf) and the error of
dot products accumulated in different formats (ch03_dotprod.pdf)."""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lmstyle as lm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from ch03_formats import quantize  # noqa: E402

lm.setup(accent="424949")
COL = {"bf16": lm.CORAL, "fp16": lm.GOLD, "fp32": lm.ACCENT}

# ---------------------------------------------------------------- stagnation
rng = np.random.default_rng(7)
n = 20000
xs = quantize(rng.uniform(0, 0.2, n), "bf16")      # inputs exactly representable in all three
exact = np.cumsum(xs)
fig, ax = lm.figure("text", aspect=0.56)
k = np.arange(1, n + 1)
ax.plot(k, exact, color=lm.GRAY, lw=3.2, alpha=0.35, solid_capstyle="butt")
for fmt in ["fp32", "fp16", "bf16"]:
    s, run = 0.0, np.empty(n)
    for i in range(n):
        s = float(quantize(s + xs[i], fmt))
        run[i] = s
    ax.plot(k, run, color=COL[fmt], lw=1.4)
    print(fmt, "final", run[-1], "exact", exact[-1])
    if fmt != "fp32":
        ax.text(n * 1.08, run[-1], f"{fmt}: stuck at {run[-1]:.0f}", color=COL[fmt],
                fontsize=8.5, va="center")
    else:
        ax.text(n * 1.08, run[-1], f"fp32: {run[-1]:.1f}\n(exact: {exact[-1]:.1f})", color=COL[fmt],
                fontsize=8.5, va="center")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, n)
ax.set_ylim(0.05, 4000)
ax.set_xlabel("number of terms added")
ax.set_ylabel("running sum")
# the stall condition, drawn for bf16
lm.annotate(ax, "next term < half the gap:\nevery addition rounds away",
            xy=(2500, 66), xytext=(3, 250), color=COL["bf16"])
lm.save(fig, __file__, "ch03_stagnation")


# ---------------------------------------------------------------- dot products
def seqsum(p, fmt):
    s = np.zeros(p.shape[0])
    for j in range(p.shape[1]):
        s = quantize(s + p[:, j], fmt)
    return s


def pairsum(p, fmt):
    while p.shape[1] > 1:
        p = quantize(p[:, 0::2] + p[:, 1::2], fmt)
    return p[:, 0]


ns = 2 ** np.arange(6, 15)
T = 300
res = {}
for kind in ["gauss", "pos"]:
    for n in ns:
        if kind == "gauss":
            x = quantize(rng.standard_normal((T, n)), "bf16")
            y = quantize(rng.standard_normal((T, n)), "bf16")
        else:
            x = quantize(rng.random((T, n)), "bf16")
            y = x
        p = x * y                     # bf16 x bf16 products are exact in fp32
        ex = p.sum(1)
        for fmt in ["bf16", "fp16", "fp32"]:
            e = np.abs(seqsum(p, fmt) - ex) / np.abs(ex)
            res[(kind, fmt, n)] = np.median(e)
        e = np.abs(pairsum(p, "bf16") - ex) / np.abs(ex)
        res[(kind, "pair", n)] = np.median(e)

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.65), sharey=True,
                         gridspec_kw=dict(wspace=0.12))
for ax, kind, title in [(axes[0], "gauss", "(a) mixed signs (a typical matmul entry)"),
                        (axes[1], "pos", "(b) all positive (a sum of squares)")]:
    ax.axhspan(1e-9, 2.0**-9, color=lm.GREEN, alpha=0.07, lw=0)
    ax.axhline(2.0**-9, color=lm.GREEN, lw=0.8, ls="--")
    for fmt in ["bf16", "fp16", "fp32"]:
        ax.plot(ns, [res[(kind, fmt, n)] for n in ns], "o-", ms=2.8, color=COL[fmt], lw=1.4)
    ax.plot(ns, [res[(kind, "pair", n)] for n in ns], "o--", ms=2.4, color=lm.CORAL,
            lw=1.0, alpha=0.75)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(5e-9, 3)
    ax.set_xticks([2.0**k for k in (6, 10, 14)])
    ax.set_xticklabels([r"$2^{6}$", r"$2^{10}$", r"$2^{14}$"])
    ax.minorticks_off()
    ax.set_xlabel(r"length $n$ of the dot product")
    ax.set_title(title, loc="left", fontsize=8.5)
ax = axes[0]
ax.set_ylabel("median relative error")
ax.text(2.0**6.2, 9e-5, "below this line: smaller than the\nunavoidable bf16 rounding of the output",
        fontsize=7.2, color=lm.GREEN, va="top")
ax.text(2.0**13.3, res[("gauss", "bf16", ns[-1])] * 1.9, "bf16 acc.", color=COL["bf16"], fontsize=8, ha="center")
ax.text(2.0**6.9, res[("gauss", "fp16", 2**6)] * 0.3, "fp16 acc.", color=COL["fp16"], fontsize=8, ha="center")
ax.text(2.0**13.3, res[("gauss", "fp32", ns[-1])] * 0.12, "fp32 acc.", color=COL["fp32"], fontsize=8, ha="center")
ax = axes[1]
ax.text(2.0**9.6, res[("pos", "pair", 2**10)] * 0.3, "bf16, pairwise", color=lm.CORAL,
        fontsize=7.5, ha="left", va="top", alpha=0.9)
for (kind, fmt) in [("pos", "bf16"), ("pos", "fp16"), ("pos", "fp32")]:
    print(kind, fmt, [f"{res[(kind, fmt, n)]:.1e}" for n in ns])
print("pair", [f"{res[('pos', 'pair', n)]:.1e}" for n in ns])
lm.save(fig, __file__, "ch03_dotprod")
