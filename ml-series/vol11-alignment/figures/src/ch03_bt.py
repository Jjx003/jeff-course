"""Ch 3: Bradley-Terry from noisy judgements (random utility).

Each judgement perceives response i's quality as U_i = r_i + eps_i with
eps_i standard Gumbel. (a) Densities of U_A (r_A = 1) and U_B (r_B = 0).
(b) The difference U_A - U_B is logistic with location 1; the shaded area,
P(U_A > U_B), equals sigma(1) = 0.731. (c) P(A preferred) as a function of
Delta = r_A - r_B: the logistic sigmoid (Gumbel noise), a Monte Carlo check
(200,000 seeded draws per dot), and the Thurstone-Mosteller probit curve
Phi(Delta / 1.7) (Gaussian noise, rescaled) for comparison.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda z: 1 / (1 + np.exp(-z))
gpdf = lambda u, m: np.exp(-(u - m)) * np.exp(-np.exp(-(u - m)))

fig, (a1, a2, a3) = lm.figure("wide", aspect=0.30, ncols=3,
                              gridspec_kw=dict(wspace=0.38))
u = np.linspace(-3, 6, 600)
for m, c, lab, xt in [(0, lm.CORAL, "$U_B$", -0.55), (1, lm.ACCENT, "$U_A$", 1.6)]:
    a1.fill_between(u, gpdf(u, m), color=c, alpha=0.15, lw=0)
    a1.plot(u, gpdf(u, m), color=c, lw=1.6)
    a1.axvline(m, ymax=0.97, color=c, lw=0.7, ls=(0, (2, 1.5)))
    a1.text(xt, 0.385, lab, color=c, fontsize=9, ha="center")
a1.set_xlim(-2.6, 5.5)
a1.set_ylim(0, 0.44)
a1.set_yticks([])
a1.set_xticks([0, 1])
a1.set_xticklabels(["$r_B$", "$r_A$"])
for t, c in zip(a1.get_xticklabels(), [lm.CORAL, lm.ACCENT]):
    t.set_color(c)
a1.spines["left"].set_visible(False)
a1.set_xlabel("perceived quality on one occasion", fontsize=8)
a1.set_title("(a) noisy perceptions", loc="left", fontsize=8.5)

d = np.linspace(-6, 7, 600)
lpdf = sig(d - 1) * (1 - sig(d - 1))
a2.plot(d, lpdf, color=lm.PURPLE, lw=1.6)
a2.fill_between(d, lpdf, where=d > 0, color=lm.PURPLE, alpha=0.22, lw=0)
a2.axvline(0, color=lm.INK, lw=0.7)
a2.annotate(f"A preferred\n{sig(1):.3f}", xy=(2.4, 0.07), xytext=(4.6, 0.20), color=lm.PURPLE,
            fontsize=7.3, ha="left" if False else "center",
            arrowprops=dict(arrowstyle="-|>", color=lm.PURPLE, lw=0.7, shrinkA=1, shrinkB=1))
a2.annotate(f"B preferred\n{1 - sig(1):.3f}", xy=(-0.7, 0.04), xytext=(-4.0, 0.20), color=lm.GRAY,
            fontsize=7.3, ha="center",
            arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.7, shrinkA=1, shrinkB=1))
a2.set_xlim(-6, 7)
a2.set_ylim(0, 0.29)
a2.set_yticks([])
a2.spines["left"].set_visible(False)
a2.set_xticks([0, 1])
a2.set_xlabel("$U_A - U_B$", fontsize=8)
a2.set_title("(b) the difference is logistic", loc="left", fontsize=8.5)

D = np.linspace(-5, 5, 400)
rng = np.random.default_rng(0)
Ds = np.arange(-4, 4.5, 1.0)
mc = [((Dk + rng.gumbel(size=200_000)) > rng.gumbel(size=200_000)).mean() for Dk in Ds]
a3.plot(D, norm.cdf(D / 1.7), color=lm.GOLD, lw=3.2, alpha=0.55)
a3.plot(D, sig(D), color=lm.ACCENT, lw=1.4)
a3.scatter(Ds, mc, s=13, color=lm.ACCENT, edgecolor="white", lw=0.6, zorder=3)
a3.axhline(0.5, color="#DDDDDD", lw=0.6, zorder=0)
a3.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
a3.text(-4.8, 0.74, "logistic $\\sigma(\\Delta)$\n(Gumbel noise)", color=lm.ACCENT, fontsize=7.2)
a3.text(0.9, 0.13, "probit $\\Phi(\\Delta/1.7)$\n(Gaussian noise)", color=lm.WARN, fontsize=7.2)
a3.set_xlim(-5, 5)
a3.set_ylim(-0.02, 1.02)
a3.set_yticks([0, 0.5, 1])
a3.set_xlabel("$\\Delta = r_A - r_B$", fontsize=8)
a3.set_ylabel("P(A preferred)", fontsize=8)
a3.set_title("(c) win probability", loc="left", fontsize=8.5)
print("max |sigma - probit| =", np.abs(sig(D) - norm.cdf(D / 1.7)).max())
lm.save(fig, __file__, "ch03_bt")
