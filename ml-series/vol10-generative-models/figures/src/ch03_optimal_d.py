"""Chapter 3: the optimal discriminator D*(x) = p_data / (p_data + p_g)
(Figure ch03_optimal_d).

p_data = 0.5 N(-1.5, 0.5^2) + 0.5 N(1.5, 0.5^2) in every panel; the
generator's distribution p_g is (a) N(3, 0.6^2), (b) N(0.3, 1.3^2),
(c) equal to p_data.  The Jensen-Shannon divergence printed in each panel is
computed by numerical integration on a fine grid (natural logs).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
x = np.linspace(-5, 6, 4001)
dx = x[1] - x[0]
N = lambda m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
p = 0.5 * N(-1.5, 0.5) + 0.5 * N(1.5, 0.5)
qs = [N(3.0, 0.6), N(0.3, 1.3), p.copy()]
titles = ["(a) generator far away", "(b) partly overlapping", "(c) generator matches data"]


def js(p, q):
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 1e-300, p * np.log(p / m), 0.0)
        b = np.where(q > 1e-300, q * np.log(q / m), 0.0)
    return 0.5 * (a.sum() + b.sum()) * dx


fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95), sharey=True,
                        gridspec_kw=dict(wspace=0.08))
for ax, q, t in zip(axs, qs, titles):
    ax.fill_between(x, p, color=lm.GREEN, alpha=0.18, lw=0)
    ax.plot(x, p, color=lm.GREEN, lw=1.3)
    ax.fill_between(x, q, color=lm.ACCENT, alpha=0.15, lw=0)
    ax.plot(x, q, color=lm.ACCENT, lw=1.3, ls="--" if q is qs[2] else "-")
    dstar = p / (p + q + 1e-300)
    ax.axhline(0.5, color=lm.GRAY, lw=0.6, ls=":")
    ax.plot(x, dstar, color=lm.INK, lw=1.4)
    ax.set_xlim(-4, 5); ax.set_ylim(0, 1.08)
    ax.set_xticks([-3, 0, 3])
    ax.set_xlabel("$x$", labelpad=0)
    ax.set_title(t, fontsize=8.5, loc="left", pad=3)
    ax.text(0.98, 0.97, f"JS $= {js(p, q):.3f}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=lm.INK)
axs[0].set_yticks([0, 0.5, 1])
axs[0].text(-3.8, 0.89, "$D^*(x)$", fontsize=8, color=lm.INK, va="center")
axs[0].text(-2.75, 0.46, "$p_{\\mathrm{data}}$", fontsize=8.5, color=lm.GREEN)
axs[0].text(3.3, 0.72, "$p_g$", fontsize=8.5, color=lm.ACCENT)
axs[2].text(-3.9, 0.56, "$D^* = \\frac{1}{2}$ everywhere", fontsize=7.5, color=lm.INK)
lm.save(fig, __file__, "ch03_optimal_d")
