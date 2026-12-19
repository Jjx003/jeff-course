"""Chapter 1: a function and its derivative, stacked so that features line
up: where f climbs, f' > 0; where f falls, f' < 0; flat spots of f are zeros of f'."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="6C3483")
f = lambda x: 0.25 * x ** 4 - x ** 2 + 0.3 * x
fp = lambda x: x ** 3 - 2 * x + 0.3
roots = np.sort(np.roots([1, 0, -2, 0.3]).real)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.5), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.12))
fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.1)
xs = np.linspace(-2.25, 2.25, 500)
a1.plot(xs, f(xs), color=lm.INK, lw=1.7, zorder=4)
for x0 in [-1.95, -0.6, 0.65, 1.75, *roots]:
    m = fp(x0)
    c = lm.GOLD if abs(m) < 1e-9 else (lm.BLUE if m > 0 else lm.CORAL)
    half = 0.28 / np.sqrt(1 + m ** 2)
    xx = np.array([x0 - half, x0 + half])
    a1.plot(xx, f(x0) + m * (xx - x0), color=c, lw=2.2, zorder=5, solid_capstyle="round")
    a1.scatter([x0], [f(x0)], s=10, color=c, zorder=6)
for r in roots:
    for a in (a1, a2):
        a.axvline(r, color=lm.GOLD, lw=0.8, ls=(0, (3, 2)), zorder=1)
a1.text(-2.2, 1.05, r"$f(x)$", fontsize=9)
a1.text(-1.62, -0.55, "falling", color=lm.CORAL, fontsize=7.8, ha="center")
a1.text(-0.62, -0.25, "rising", color=lm.BLUE, fontsize=7.8, ha="center")
a1.text(0.62, -0.55, "falling", color=lm.CORAL, fontsize=7.8, ha="center")
a1.text(2.02, -1.0, "rising", color=lm.BLUE, fontsize=7.8, ha="center")
a1.text(roots[1] + 0.12, 0.6, "flat", color=lm.GOLD, fontsize=7.8)
a1.set_ylim(-1.6, 1.4); a1.set_yticks([-1, 0, 1])

a2.plot(xs, fp(xs), color=lm.ACCENT, lw=1.7, zorder=4)
a2.axhline(0, color="#BBBBBB", lw=0.7, zorder=0)
a2.fill_between(xs, fp(xs), 0, where=fp(xs) > 0, color=lm.BLUE, alpha=0.13, lw=0)
a2.fill_between(xs, fp(xs), 0, where=fp(xs) < 0, color=lm.CORAL, alpha=0.13, lw=0)
a2.scatter(roots, [0, 0, 0], s=16, color=lm.GOLD, zorder=6)
a2.text(-2.2, 2.0, r"$f'(x)$", fontsize=9, color=lm.ACCENT)
a2.text(-0.65, 0.5, r"$f'>0$", color=lm.BLUE, fontsize=7.8, ha="center")
a2.text(0.75, -1.7, r"$f'<0$", color=lm.CORAL, fontsize=7.8, ha="center")
a2.text(roots[1] + 0.12, 1.3, r"$f'=0$", color=lm.GOLD, fontsize=7.8)
a2.set_ylim(-3, 3); a2.set_yticks([-2, 0, 2])
a2.set_xlim(-2.25, 2.25); a2.set_xlabel(r"$x$", labelpad=1)
lm.save(fig, __file__, "ch01_f_fprime")
print(roots, f(roots))
