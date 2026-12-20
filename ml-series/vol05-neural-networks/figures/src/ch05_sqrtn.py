"""Chapter 5: sums of n random terms grow like sqrt(n).
The pre-activation a = sum_k W_k x_k of one unit, with x_k ~ N(0,1),
over 200,000 random draws of weights and inputs.
(a) W_k ~ N(0, 1): the spread grows like sqrt(n);
(b) W_k ~ N(0, 1/n): the spread stays at 1 whatever the width."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(0)
ns = [4, 64, 1024]
cols = [lm.GOLD, lm.CORAL, lm.ACCENT]
M = 200_000
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95), gridspec_kw=dict(wspace=0.25))
for ax, scaled, lab in zip(axes, [False, True], [r"(a) $W_k\sim\mathcal{N}(0,1)$", r"(b) $W_k\sim\mathcal{N}(0,1/n)$"]):
    for n, col in zip(ns, cols):
        # a = sum of n products W_k x_k; sample in chunks to keep memory small
        a = np.concatenate([np.sum(rng.standard_normal((20_000, n)) * rng.standard_normal((20_000, n)), axis=1)
                            for _ in range(M // 20_000)])
        if scaled: a /= np.sqrt(n)
        rngx = 100 if not scaled else 5
        bins = np.linspace(-rngx, rngx, 161)
        cnt, e = np.histogram(a, bins=bins, density=True)
        ax.plot(0.5 * (e[1:] + e[:-1]), cnt, color=col, lw=1.4)
        print(n, scaled, a.std())
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(lab, fontsize=8.5, loc="left")
    ax.set_xlabel(r"pre-activation $a$", labelpad=1)
ax = axes[0]
ax.set_xlim(-100, 100); ax.set_xticks([-64, -32, 0, 32, 64])
ax.text(9, 0.165, r"$n=4$: std 2", color=lm.GOLD, fontsize=7.5)
ax.text(10, 0.045, r"$n=64$: std 8", color=lm.CORAL, fontsize=7.5)
ax.text(30, 0.016, r"$n=1024$: std 32", color=lm.ACCENT, fontsize=7.5)
ax.set_ylim(0, 0.2)
ax = axes[1]
ax.set_xlim(-4, 4); ax.set_xticks([-2, 0, 2])
ax.text(1.25, 0.38, "all three:\nstd 1", color=lm.INK, fontsize=7.5)
lm.save(fig, __file__, "ch05_sqrtn")
