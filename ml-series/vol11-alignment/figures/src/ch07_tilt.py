"""Ch 7: with a 0/1 verifier, the KL-regularised optimum just multiplies the odds.

The optimum of E[r] - beta KL(pi || pi_ref) is pi* = pi_ref exp(r / beta) / Z
(Chapter 5). With r in {0, 1}, every correct response is scaled by e^{1/beta}
and every wrong one by 1, so the probability of being correct goes from p to
p* = p e^{1/beta} / (p e^{1/beta} + 1 - p): the odds are multiplied by e^{1/beta}.
(a) One prompt, ten solution paths under pi_ref (toy numbers, three correct),
    and the optimum for beta = 0.5. (b) p* against p for three betas.
The closed form is checked against gradient ascent on the objective.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")

ref = np.array([0.22, 0.16, 0.13, 0.11, 0.09, 0.08, 0.07, 0.06, 0.05, 0.03])
ok = np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0], bool)
beta = 0.5
w = np.exp(ok / beta)
opt = ref * w / (ref * w).sum()

# check: gradient ascent on J = sum pi r - beta sum pi log(pi/ref)
z = np.log(ref).copy()
for _ in range(20000):
    p = np.exp(z - z.max()); p /= p.sum()
    g = ok - beta * (np.log(p / ref) + 1)
    z += 0.5 * p * (g - p @ g)
p = np.exp(z - z.max()); p /= p.sum()
assert np.abs(p - opt).max() < 1e-6
P0, P1 = ref[ok].sum(), opt[ok].sum()
print(f"p_ref(correct)={P0:.3f}  p*(correct)={P1:.3f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.28))
x = np.arange(10)
cols = np.where(ok, lm.GREEN, lm.CORAL)
a1.bar(x, opt, width=0.62, color=cols, alpha=0.85, zorder=2)
a1.bar(x, ref, width=0.62, facecolor="none", edgecolor="#444444", lw=0.8,
       ls=(0, (2.2, 1.5)), zorder=3)
for xi, v0, v1, o in zip(x, ref, opt, ok):
    a1.text(xi, max(v0, v1) + 0.008, f"{v1:.2f}", ha="center", fontsize=6.8,
            color=lm.GREEN if o else lm.CORAL)
a1.set_xticks(x)
a1.set_xticklabels([f"$y_{{{i+1}}}$" for i in x], fontsize=7.5)
a1.set_ylim(0, 0.43)
a1.set_ylabel("probability")
a1.set_xlabel("solution paths for one prompt")
a1.text(3.45, 0.405, "dashed: $\\pi_{\\mathrm{ref}}$, correct in total " + f"{P0:.2f}",
        ha="left", fontsize=7.3, color="#444444")
a1.text(3.45, 0.375, f"filled: $\\pi^\\star$ ($\\beta = {beta}$), correct in total {P1:.2f}",
        ha="left", fontsize=7.3, color=lm.INK)
a1.text(3.45, 0.345, "green = verifier says correct", ha="left", fontsize=7.3,
        color=lm.GREEN)
a1.set_title("(a) every correct path is scaled by $e^{1/\\beta}$", loc="left", fontsize=8.5)

pp = np.linspace(0, 1, 400)
for b, col in [(1.0, lm.GOLD), (0.5, lm.ACCENT), (0.25, lm.PURPLE)]:
    e = np.exp(1 / b)
    a2.plot(pp, pp * e / (pp * e + 1 - pp), color=col, lw=1.7)
a2.plot(pp, pp, color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
a2.text(0.62, 0.53, "no change", color=lm.GRAY, fontsize=7.3, rotation=33)
bb = dict(boxstyle="round,pad=0.12", fc="white", ec="none")
for b, col, xx in [(1.0, lm.GOLD, 0.30), (0.5, lm.ACCENT, 0.115), (0.25, lm.PURPLE, 0.045)]:
    e = np.exp(1 / b); yy = xx * e / (xx * e + 1 - xx)
    a2.text(xx, yy, f"$\\beta={b:g}$", color=col, fontsize=7.3, ha="center",
            va="center", bbox=bb, zorder=5)
a2.plot([P0], [P1], "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.7, zorder=4)
lm.annotate(a2, "the prompt in (a)", xy=(P0, P1), xytext=(0.42, 0.36))
a2.plot([0], [0], "o", ms=4.5, color=lm.CORAL, mec="white", mew=0.7, zorder=4, clip_on=False)
lm.annotate(a2, "$p = 0$ stays $0$", xy=(0.0, 0.0), xytext=(0.3, 0.1), color=lm.CORAL)
a2.set_xlim(0, 1); a2.set_ylim(0, 1.02)
a2.set_aspect("equal")
a2.set_xlabel("$p$: chance of a correct answer under $\\pi_{\\mathrm{ref}}$")
a2.set_ylabel("$p^\\star$: under the optimum")
a2.set_title("(b) the odds are multiplied by $e^{1/\\beta}$", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_tilt")
