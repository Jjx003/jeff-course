"""Chapter 4: the one-dimensional change of variables (Figure ch04_cov1d).

z ~ N(0, 1) is pushed through the increasing map x = g(z) = z + 1.2 tanh(2z).
Bottom: p_z.  Centre: the curve x = g(z).  Left: the exact density
p_x(x) = p_z(g^{-1}(x)) / g'(g^{-1}(x)), computed by inverting g numerically,
plus a histogram of 200,000 pushed samples as a check.  Two strips of z
carry equal-looking probability; where g stretches, the strip's mass is
spread thin.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="C2185B")

g = lambda z: z + 1.2 * np.tanh(2 * z)
dg = lambda z: 1 + 2.4 / np.cosh(2 * z) ** 2
pz = norm.pdf

zs = np.linspace(-3.2, 3.2, 801)
xs = np.linspace(g(-3.2), g(3.2), 801)
ginv = np.array([brentq(lambda z: g(z) - x, -6, 6) for x in xs])
px = pz(ginv) / dg(ginv)

rng = np.random.default_rng(0)
samp = g(rng.standard_normal(200_000))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.55))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.3], height_ratios=[2.3, 1],
                      wspace=0.05, hspace=0.05)
axc = fig.add_subplot(gs[0, 1]); axz = fig.add_subplot(gs[1, 1], sharex=axc)
axx = fig.add_subplot(gs[0, 0], sharey=axc)

bands = [((-0.15, 0.15), lm.ACCENT, "stretched:\nmass spread thin"),
         ((0.95, 1.25), lm.BLUE, "barely stretched:\ndensity kept")]
XL = (-3.2, 3.2); YL = (g(-3.2), g(3.2))

# centre: the map
axc.plot(zs, g(zs), color=lm.INK, lw=1.6)
axc.plot(zs, zs, color=lm.GRAY, lw=0.7, ls=":")
axc.text(2.25, 1.55, "$x=z$", color=lm.GRAY, fontsize=7.5, rotation=31)
axc.text(-2.9, 3.15, "$x = g(z)$", color=lm.INK, fontsize=9)
for (a, b), c, _ in bands:
    zz = np.linspace(a, b, 30)
    axc.fill_between(zz, YL[0], g(zz), color=c, alpha=0.10, lw=0)
    axc.fill_betweenx(np.linspace(g(a), g(b), 30), XL[0],
                      np.interp(np.linspace(g(a), g(b), 30), g(zz), zz),
                      color=c, alpha=0.10, lw=0)
    for zz0 in (a, b):
        axc.plot([zz0, zz0], [YL[0], g(zz0)], color=c, lw=0.6)
        axc.plot([XL[0], zz0], [g(zz0), g(zz0)], color=c, lw=0.6)
axc.set_xlim(*XL); axc.set_ylim(*YL)
axc.tick_params(labelbottom=False, labelleft=False)
lm.annotate(axc, "steep slope:\n$dg/dz = 3.4$", xy=(0.02, 0.05), xytext=(0.55, -2.6))

# bottom: p_z
axz.plot(zs, pz(zs), color=lm.INK, lw=1.3)
for (a, b), c, _ in bands:
    zz = np.linspace(a, b, 30)
    axz.fill_between(zz, 0, pz(zz), color=c, alpha=0.55, lw=0)
axz.set_ylim(0, 0.46); axz.set_yticks([])
axz.spines["left"].set_visible(False)
axz.set_xlabel("$z$", labelpad=1)
axz.text(1.9, 0.3, "$p_z(z)$", fontsize=9)

# left: p_x, density to the left
axx.plot(px, xs, color=lm.INK, lw=1.3)
h, e = np.histogram(samp, bins=90, range=YL, density=True)
axx.stairs(h, e, orientation="horizontal", color=lm.GRAY, alpha=0.13, fill=True, lw=0)
for (a, b), c, lab in bands:
    m = (xs >= g(a)) & (xs <= g(b))
    axx.fill_betweenx(xs[m], 0, px[m], color=c, alpha=0.55, lw=0)
axx.set_xlim(0.3, 0); axx.set_xticks([])
axx.spines["bottom"].set_visible(False)
axx.spines["right"].set_visible(False); axx.spines["left"].set_visible(True)
axx.set_ylabel("$x$", labelpad=1)
axx.text(0.295, 3.55, "$p_x(x)$", fontsize=9)

# labels for the bands (in the empty corner)
axe = fig.add_subplot(gs[1, 0]); axe.axis("off")
for y, t, c in [(0.86, "near $z=0$:", lm.ACCENT), (0.68, "stretched $3.3\\times$", lm.ACCENT),
                (0.40, "near $z=1.1$:", lm.BLUE), (0.22, "stretched $1.1\\times$", lm.BLUE)]:
    axe.text(0.08, y, t, color=c, fontsize=7.5, transform=axe.transAxes)

lm.save(fig, __file__, "ch04_cov1d")
