"""Chapter 1: high-dimensional Gaussians live on a thin shell (Figure ch01_shell).

(a) Exact density of the radius r = ||z|| when z ~ N(0, I_D) (the chi
    distribution) for D = 1, 10, 100, 1000, with 2,000 simulated radii per D
    as a check (histogram outlines).
(b) For D = 100: the density of N(0, I) at a single point at radius r (falls
    like exp(-r^2/2)), the surface area of the sphere of radius r (grows like
    r^(D-1)), and their product, the density of the radius; all on a log
    scale, each shifted so that its maximum over the plotted range is 1.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
import lmstyle as lm

lm.setup(accent="C2185B")


def chi_logpdf(r, D):
    return (D - 1) * np.log(r) - r ** 2 / 2 - (D / 2 - 1) * np.log(2) - gammaln(D / 2)


rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25),
                        gridspec_kw=dict(width_ratios=[1.3, 0.85], wspace=0.28))
ax = axs[0]
r = np.linspace(1e-3, 36, 3000)
cols = [lm.GRAY, lm.BLUE, lm.PURPLE, lm.ACCENT]
for D, c in zip([1, 10, 100, 1000], cols):
    f = np.exp(chi_logpdf(r, D))
    ax.fill_between(r, f, color=c, alpha=0.15, lw=0)
    ax.plot(r, f, color=c, lw=1.4)
    sim = np.linalg.norm(rng.standard_normal((2000, D)), axis=1)
    ax.hist(sim, bins=40, density=True, histtype="step", color=c, lw=0.5, alpha=0.8)
    pk = np.sqrt(D - 1) if D > 1 else 0.0
    ax.text(pk if D > 1 else 2.9, f.max() + 0.075 if D > 1 else 0.86, f"$D={D}$", ha="center", fontsize=7.5, color=c)
    ax.axvline(np.sqrt(D), color=c, lw=0.6, ls=":", ymax=0.12)
ax.set_xlim(0, 36); ax.set_ylim(0, 0.98)
ax.set_xticks([0, np.sqrt(10), 10, 20, np.sqrt(1000)])
ax.set_xticklabels(["0", "$\\sqrt{10}$", "10", "20", "$\\sqrt{1000}$"])
ax.set_xlabel("distance from the mode, $r = \\|\\mathbf{z}\\|$", labelpad=1)
ax.set_ylabel("density of $r$", labelpad=1)
ax.set_title("(a) where samples of $\\mathcal{N}(\\mathbf{0}, \\mathbf{I}_D)$ land", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
D = 100
r = np.linspace(0.05, 16, 800)
lp = -r ** 2 / 2
la = (D - 1) * np.log(r)
lprod = lp + la
for y, c, lab in [(lp, lm.BLUE, "density at\none point"),
                  (la, lm.GRAY, "space at\nradius $r$"),
                  (lprod, lm.ACCENT, "product:\nwhere the\nsamples are")]:
    yy = (y - y.max()) / np.log(10)
    ax.plot(r, yy, color=c, lw=1.5)
    ax.text(16.6, yy[-1] + {lm.GRAY: 3, lm.ACCENT: -7}.get(c, 0), lab, color=c, fontsize=7.5, linespacing=1.0, ha="left", va="center", clip_on=False)
ax.axvline(np.sqrt(D - 1), color=lm.ACCENT, lw=0.6, ls=":")
ax.set_ylim(-60, 4); ax.set_xlim(0, 16)
ax.set_yticks([0, -20, -40, -60]); ax.set_yticklabels(["$1$", "$10^{-20}$", "$10^{-40}$", "$10^{-60}$"])
ax.set_xticks([0, 5, 10, 15])
ax.set_xlabel("radius $r$", labelpad=1)
ax.set_title("(b) why, for $D = 100$", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch01_shell")
