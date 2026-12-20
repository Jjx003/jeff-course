"""Chapter 1: error of forward and central differences for the sigmoid's
derivative at x = 1, as a function of h (float64). Truncation error falls
as h shrinks; rounding error rises; the total is a V."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="6C3483")
sig = lambda z: 1 / (1 + np.exp(-z))
x = 1.0
s = sig(x); d1 = s * (1 - s); d2 = d1 * (1 - 2 * s); d3 = d1 * (1 - 6 * s + 6 * s * s)
eps = np.finfo(float).eps
h = np.logspace(-15, -0.3, 600)

fig, ax = lm.figure("text", aspect=0.68)
hp = np.logspace(-15, -0.3, 140)
fp_ = np.abs((sig(x + hp) - sig(x)) / hp - d1)
cp_ = np.abs((sig(x + hp) - sig(x - hp)) / (2 * hp) - d1)
mf, mc = fp_ > 0, cp_ > 0
ax.scatter(hp[mf], fp_[mf], s=6, color=lm.CORAL, alpha=0.9, lw=0, zorder=4)
ax.scatter(hp[mc], cp_[mc], s=6, color=lm.BLUE, alpha=0.9, lw=0, zorder=4)
# simple error models (dashed)
ax.loglog(h, h / 2 * abs(d2), color=lm.CORAL, lw=0.9, ls=(0, (3, 2)))
ax.loglog(h, h ** 2 / 6 * abs(d3), color=lm.BLUE, lw=0.9, ls=(0, (3, 2)))
ax.loglog(h, eps * s / h, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
ax.set_xlim(1e-15, 0.5); ax.set_ylim(1e-14, 1)
ax.set_xlabel(r"step size $h$", labelpad=1)
ax.set_ylabel("absolute error", labelpad=2)
ax.text(1.5e-3, 3e-3, "forward\ndifference", color=lm.CORAL, fontsize=8, ha="right")
ax.text(5e-3, 1e-9, "central\ndifference", color=lm.BLUE, fontsize=8, ha="left")
lm.annotate(ax, "rounding error\n" r"$\approx \varepsilon\,|f(x)|/h$", xy=(3e-14, 5e-3),
            xytext=(2e-15, 1e-11), color=lm.GRAY)
ax.text(6e-5, 1.5e-4, r"truncation $\approx h\,|f''|/2$", color=lm.CORAL, fontsize=7.8, ha="right")
ax.text(2e-3, 1.5e-12, "truncation\n" r"$\approx h^2|f'''|/6$", color=lm.BLUE, fontsize=7.8, ha="left")
hf = np.sqrt(2 * eps * s / abs(d2)); hc = (3 * eps * s / abs(d3)) ** (1 / 3)
print("model best h", hf, hc)
ax.axvline(hf, color=lm.CORAL, lw=0.6, alpha=0.5, zorder=0)
ax.axvline(hc, color=lm.BLUE, lw=0.6, alpha=0.5, zorder=0)
ax.text(hf * 0.7, 3e-14, r"$h^\star\approx 6\times10^{-8}$", color=lm.CORAL, fontsize=7.6, ha="right")
ax.text(hc * 1.4, 3e-14, r"$h^\star\approx 2\times10^{-5}$", color=lm.BLUE, fontsize=7.6, ha="left")
ax.set_xticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3])
lm.save(fig, __file__, "ch01_numerr")
print("d1,d2,d3", d1, d2, d3)
