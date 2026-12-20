"""Chapter 3: relative rounding error across the range (ch03_relerr.pdf) and
where exp() overflows (ch03_exp.pdf, margin)."""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lmstyle as lm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from ch03_formats import quantize, params  # noqa: E402

lm.setup(accent="424949")


def worst_relerr(x, fmt):
    """Largest relative error of rounding anywhere near x: half the local gap
    divided by x (the exact envelope; actual errors lie below it)."""
    E, M, vmax, _, emin = params(fmt)
    e = np.maximum(np.floor(np.log2(x)), emin)
    return np.minimum(0.5 * np.exp2(e - M) / x, 1.0)


# ---------------------------------------------------------------- relerr
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.55),
                         gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.32))

ax = axes[0]
x = np.exp2(np.linspace(-27, 17, 20000))
env = worst_relerr(x, "fp16")
env[x > 65504] = np.nan
ax.fill_between(x, 1e-6, env, color=lm.ACCENT, alpha=0.12, lw=0)
ax.plot(x, env, color=lm.ACCENT, lw=1.0)
# random actual errors
rng = np.random.default_rng(3)
xs = np.exp2(rng.uniform(-27, 15.99, 1500))
err = np.abs(quantize(xs, "fp16") - xs) / xs
ax.scatter(xs, np.maximum(err, 1.2e-6), s=2, color=lm.BLUE, alpha=0.5, lw=0, zorder=3)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_ylim(1e-6, 2)
ax.set_xlim(2.0**-27, 2.0**17.5)
ax.axvspan(2.0**-27, 2.0**-24, color=lm.CORAL, alpha=0.10, lw=0)
ax.axvspan(2.0**-24, 2.0**-14, color=lm.GOLD, alpha=0.12, lw=0)
ax.axvspan(65504, 2.0**17.5, color=lm.CORAL, alpha=0.10, lw=0)
ax.axhline(2.0**-11, color=lm.GRAY, lw=0.7, ls="--")
ax.text(2.0**-2, 2.0**-11 * 1.6, r"$u = 2^{-11}$", fontsize=7.5, color=lm.GRAY, ha="center")
lm.annotate(ax, "rounds to 0", xy=(2.0**-25.5, 1.0), xytext=(2.0**-21, 0.25), color=lm.CORAL)
ax.text(2.0**-19, 1.6e-6, "subnormals:\nprecision\ndrains away", fontsize=7.5,
        color=lm.WARN, ha="center", va="bottom",
        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
ax.text(2.0**3.5, 2e-6, "normal range:\nsame relative precision\nat every scale",
        fontsize=7.5, color=lm.INK, ha="center")
lm.annotate(ax, "overflow to inf", xy=(2.0**16.6, 0.05), xytext=(2.0**4, 0.2), color=lm.CORAL)
ax.set_xticks([2.0**k for k in (-24, -14, 0, 16)])
ax.set_xticklabels([r"$2^{-24}$", r"$2^{-14}$", r"$1$", r"$2^{16}$"])
ax.minorticks_off()
ax.set_xlabel(r"value $x$")
ax.set_ylabel("relative rounding error")
ax.set_title("(a) fp16, across its whole range", loc="left", fontsize=8.5)

ax = axes[1]
x = np.linspace(0.75, 4.25, 6000)
for fmt, c, lab, yl in [("bf16", lm.CORAL, "bf16", 2.0**-8), ("fp16", lm.ACCENT, "fp16", 2.0**-11)]:
    ax.plot(x, worst_relerr(x, fmt), color=c, lw=1.2)
ax.set_yscale("log", base=2)
ax.set_ylim(2.0**-13, 2.0**-6.5)
ax.set_xlim(0.75, 4.25)
ax.set_xticks([1, 2, 3, 4])
ax.set_yticks([2.0**-8, 2.0**-9, 2.0**-11, 2.0**-12])
ax.set_yticklabels([r"$2^{-8}$", r"$2^{-9}$", r"$2^{-11}$", r"$2^{-12}$"])
ax.minorticks_off()
ax.text(3.0, 2.0**-7.5, "bf16", color=lm.CORAL, fontsize=8.5, ha="center")
ax.text(3.0, 2.0**-12.75, "fp16", color=lm.ACCENT, fontsize=8.5, ha="center")
lm.annotate(ax, "gap doubles,\nerror jumps", xy=(2.02, 2.0**-8.05), xytext=(2.35, 2.0**-10.3))
ax.set_xlabel(r"value $x$")
ax.set_title("(b) zoom: worst case near 1 to 4", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_relerr")

# ---------------------------------------------------------------- exp (margin)
fig, ax = lm.figure("margin", aspect=1.15)
x = np.linspace(0, 14, 400)
ax.plot(x, np.exp(x), color=lm.ACCENT, lw=1.5)
ax.set_yscale("log")
for v, name, c in [(65504, "fp16 max", lm.CORAL), (448, "E4M3 max", lm.PURPLE)]:
    ax.axhline(v, color=c, lw=0.8, ls="--")
    xc = np.log(v)
    ax.plot([xc], [v], "o", color=c, ms=3)
    ax.text(0.3, v * 2.2, name, color=c, fontsize=7)
    ax.text(xc + 0.4, v / 9, f"{xc:.1f}", color=c, fontsize=7)
ax.set_xlim(0, 14)
ax.set_ylim(1, 1e6)
ax.set_xticks([0, 5, 10])
ax.set_yticks([1, 1e2, 1e4, 1e6])
ax.set_xlabel(r"$x$", labelpad=1)
ax.text(12.3, 1.8e5, r"$e^x$", color=lm.ACCENT, fontsize=8, ha="right")
ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch03_exp")
