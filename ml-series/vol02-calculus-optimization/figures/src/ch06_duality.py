"""Duality pictured: supporting lines under the set of achievable (g, f) pairs."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm, S5, MUSTAR, FEAS, label, white_halo

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.35),
                         gridspec_kw=dict(wspace=0.32))
# (a) achievable region for the disk problem: g = r^2 - 1, (r - sqrt5)^2 <= f <= (r + sqrt5)^2
ax = axes[0]
r = np.linspace(0, 2.4, 400)
gg = r ** 2 - 1
lo = (r - S5) ** 2; hi = (r + S5) ** 2
ax.fill_between(gg, lo, np.minimum(hi, 9), color='#E9E1F0', lw=0, zorder=0)
ax.plot(gg, lo, color=lm.ACCENT, lw=1.3)
ax.axvspan(-1.2, 0, color=lm.GREEN, alpha=0.12, lw=0, zorder=1)
ax.axvline(0, color=lm.GREEN, lw=0.8)
pstar = (S5 - 1) ** 2
q = lambda m: 5 * m / (1 + m) - m
G = np.linspace(-1.2, 4.5, 10)
for m, col, ls in [(0.3, lm.GRAY, "--"), (MUSTAR, lm.CORAL, "-"), (3.0, lm.GRAY, ":")]:
    ax.plot(G, q(m) - m * G, color=col, lw=1.0, ls=ls)
    ax.plot(0, q(m), "o", color=col, ms=3.2, zorder=6)
ax.plot(0, pstar, "o", color=lm.GOLD, mec="white", ms=6, zorder=7)
white_halo(label(ax, (0.25, pstar + 0.25), r"$p^*$", size=8, ha="left"))
white_halo(label(ax, (2.0, 5.6), "achievable\n$(g(\\mathbf{x}), f(\\mathbf{x}))$", color=lm.ACCENT, size=7))
white_halo(label(ax, (-0.62, 7.7), "feasible", color="#1f6e37", size=7))
white_halo(label(ax, (3.3, 0.55), "slope $-\\mu$", color=lm.INK, size=7))
ax.set_xlim(-1.2, 4.5); ax.set_ylim(-0.6, 8.5)
ax.set_xlabel(r"constraint value $g$"); ax.set_ylabel(r"objective value $f$")
ax.set_title("(a) lines under the set", fontsize=8.5, loc="left")

# (b) the dual function
bx = axes[1]
m = np.linspace(0, 5, 400)
bx.plot(m, q(m), color=lm.CORAL, lw=1.6)
bx.axhline(pstar, color=lm.GOLD, lw=1.0, ls="--")
bx.plot(MUSTAR, pstar, "o", color=lm.GOLD, mec="white", ms=6, zorder=5)
for mm, col in [(0.3, lm.GRAY), (3.0, lm.GRAY)]:
    bx.plot(mm, q(mm), "o", color=col, ms=3.2)
white_halo(label(bx, (4.95, pstar + 0.18), r"$p^*$", size=8, ha="right", va="bottom"))
white_halo(label(bx, (2.4, 0.35), r"$q(\mu)$: every value" "\n" r"is a lower bound", color=lm.CORAL, size=7, ha="left"))
bx.annotate(r"$\mu^*=\sqrt{5}-1$", xy=(MUSTAR, pstar), xytext=(0.15, 2.1), fontsize=7.5,
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color=lm.INK, shrinkB=4))
bx.set_xlim(0, 5); bx.set_ylim(-0.1, 2.5)
bx.set_xlabel(r"multiplier $\mu$"); bx.set_ylabel(r"dual value $q(\mu)$")
bx.set_title("(b) the dual function", fontsize=8.5, loc="left")

# (c) non-convex: image set is the graph of f(x) = (x^2-1)^2 - x/2, constraint g(x) = x <= 0
cx = axes[2]
x = np.linspace(-1.55, 1.55, 400)
f = (x ** 2 - 1) ** 2 - 0.5 * x
cx.axvspan(-1.6, 0, color=FEAS, zorder=0)
cx.axvline(0, color=lm.GREEN, lw=0.8)
cx.plot(x, f, color=lm.ACCENT, lw=1.5)
cx.plot(x, -0.5 * x, color=lm.CORAL, lw=1.0)
xf = x[x <= 0]; i = np.argmin(xf ** 0 * ((xf ** 2 - 1) ** 2 - 0.5 * xf))
ps = ((xf ** 2 - 1) ** 2 - 0.5 * xf)[i]
cx.plot(xf[i], ps, "o", color=lm.GOLD, mec="white", ms=6, zorder=6)
cx.plot([0, 0], [0, ps], color=lm.INK, lw=0.8)
cx.plot(0, 0, "o", color=lm.CORAL, ms=3.5, zorder=6)
cx.plot([-0.05, 0.05], [ps, ps], color=lm.INK, lw=0.8)
white_halo(label(cx, (0.07, ps / 2), "duality\ngap", size=7, ha="left"))
white_halo(label(cx, (-1.0, ps - 0.25), r"$p^*$", size=8))
white_halo(label(cx, (0.55, -0.55), r"$d^*=0$", color=lm.CORAL, size=7.5))
cx.set_xlim(-1.6, 1.6); cx.set_ylim(-0.9, 2.0)
cx.set_xlabel(r"constraint value $g=x$"); cx.set_ylabel(r"$f$")
cx.set_title("(c) a non-convex problem", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_duality")
