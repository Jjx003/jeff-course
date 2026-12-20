"""Chapter 4: why continuous models need dequantised data (Figure ch04_dequant).

A toy 'pixel' with eight integer values and probabilities P.  (a) the true
probability mass function.  (b) a continuous density that cheats: narrow
Gaussians (sigma = 0.04) sitting on the integers; its density, and hence its
log-likelihood on the integer data, grows without bound as sigma -> 0.
(c) after adding u ~ Uniform[0, 1) to each value the data density is the
step function P_k on [k, k+1); a smooth model density (the step function
blurred with a Gaussian of s.d. 0.3) gives P(x = 3) as the area over [3, 4).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="C2185B")
P = np.array([0.04, 0.10, 0.20, 0.25, 0.18, 0.12, 0.07, 0.04])
k = np.arange(8)

fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.75),
                        gridspec_kw=dict(wspace=0.38))
# (a)
ax = axs[0]
ax.vlines(k, 0, P, color=lm.INK, lw=1.4)
ax.plot(k, P, "o", color=lm.INK, ms=3)
ax.set_ylim(0, 0.3); ax.set_yticks([0, 0.1, 0.2, 0.3]); ax.set_title("(a) integer data: $P(x)$", fontsize=8, pad=3)
# (b)
ax = axs[1]
sig = 0.04
xs = np.linspace(-0.5, 8.0, 4000)
dens = sum(p * norm.pdf(xs, kk, sig) for p, kk in zip(P, k))
ax.plot(xs, dens, color=lm.CORAL, lw=1.0)
ax.fill_between(xs, dens, color=lm.CORAL, alpha=0.2, lw=0)
ax.set_ylim(0, 3.3); ax.set_yticks([0, 1, 2, 3])
ax.set_title("(b) a cheating density", fontsize=8, pad=3)
ax.text(4.3, 2.45, "spikes $\\to\\infty$\nas width $\\to 0$", fontsize=7, color=lm.CORAL)
# (c)
ax = axs[2]
xf = np.linspace(-1.5, 9.5, 2200)
step = np.where((xf >= 0) & (xf < 8), P[np.clip(np.floor(xf).astype(int), 0, 7)], 0.0)
dx = xf[1] - xf[0]
ker = norm.pdf(np.arange(-300, 301) * dx, 0, 0.3) * dx
smooth = np.convolve(step, ker, mode="same")
ax.stairs(P, np.arange(9), color=lm.GRAY, lw=0.9)
ax.plot(xf, smooth, color=lm.ACCENT, lw=1.5)
m = (xf >= 3) & (xf <= 4)
ax.fill_between(xf[m], smooth[m], color=lm.ACCENT, alpha=0.3, lw=0)
area = smooth[m].sum() * dx
print(f"area over [3,4) = {area:.3f} (true P(3) = {P[3]})")
ax.set_xlim(-1, 9); ax.set_ylim(0, 0.3); ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_title("(c) dequantised: $x+u$", fontsize=8, pad=3)
lm.annotate(ax, f"area $\\approx P(3)$", xy=(3.5, 0.12), xytext=(5.2, 0.24),
            color=lm.ACCENT)
for ax in axs:
    ax.set_xticks([0, 2, 4, 6, 8]); ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch04_dequant")
