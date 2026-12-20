"""Ch 6: a judge needs discrimination, not generation.

A generator produces a correct answer with probability p = 0.3. A judge
scores every candidate: s ~ N(d, 1) for correct answers and s ~ N(0, 1) for
wrong ones, so d is the judge's discrimination (d = 0: no better than a
coin; d = inf: a perfect checker). We sample n candidates and keep the one
the judge scores highest. Exact accuracy:
  P(correct) = sum_k Binom(k; n, p) * k * int phi(s-d) Phi(s-d)^(k-1) Phi(s)^(n-k) ds.
(a) The two score distributions for d = 1, and the shaded pick of a
best-of-8 batch (one seeded draw). (b) Accuracy of best-of-n vs n for
several d; dots are Monte Carlo checks (100,000 seeded trials).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import norm, binom
from scipy.integrate import quad
import lmstyle as lm

lm.setup(accent="2E86C1")
P = 0.3


def bon(n, d):
    if np.isinf(d):
        return 1 - (1 - P) ** n
    tot = 0.0
    for k in range(1, n + 1):
        f = lambda s: k * norm.pdf(s - d) * norm.cdf(s - d) ** (k - 1) * norm.cdf(s) ** (n - k)
        tot += binom.pmf(k, n, P) * quad(f, -10, 14)[0]
    return tot


fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.28))
# (a) score distributions
s = np.linspace(-3.5, 4.5, 400)
d = 1.0
a1.fill_between(s, 0, (1 - P) * norm.pdf(s), color=lm.CORAL, alpha=0.18, lw=0)
a1.plot(s, (1 - P) * norm.pdf(s), color=lm.CORAL, lw=1.5)
a1.fill_between(s, 0, P * norm.pdf(s - d), color=lm.GREEN, alpha=0.22, lw=0)
a1.plot(s, P * norm.pdf(s - d), color=lm.GREEN, lw=1.5)
a1.text(-2.9, 0.22, "wrong\nanswers (70%)", color=lm.CORAL, fontsize=7.5)
a1.text(1.75, 0.115, "correct\nanswers (30%)", color=lm.GREEN, fontsize=7.5)
rng = np.random.default_rng(3)
corr = rng.random(8) < P
sc = rng.standard_normal(8) + d * corr
for c, v in zip(corr, sc):
    a1.plot([v, v], [-0.035, -0.012], color=lm.GREEN if c else lm.CORAL, lw=1.6,
            solid_capstyle="butt")
best = sc.argmax()
lm.annotate(a1, "judge keeps the\nhighest score", xy=(sc[best], -0.012),
            xytext=(2.05, 0.2), color=lm.INK)
a1.plot([0, 0], [0, (1 - P) * norm.pdf(0)], color=lm.CORAL, lw=0.7, ls=(0, (2, 2)))
a1.plot([d, d], [0, P * norm.pdf(0)], color=lm.GREEN, lw=0.7, ls=(0, (2, 2)))
a1.annotate("", xy=(d, 0.045), xytext=(0, 0.045),
            arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.7, shrinkA=0, shrinkB=0))
a1.text(d / 2, 0.052, "$d$", ha="center", fontsize=8)
a1.axhline(0, color="#777777", lw=0.6)
a1.set_ylim(-0.045, 0.3)
a1.set_yticks([])
a1.spines["left"].set_visible(False)
a1.set_xlabel("judge's score $s$")
a1.set_title("(a) a judge with discrimination $d = 1$", loc="left", fontsize=8.5)

# (b) accuracy vs n
ns = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
cols = {0.0: lm.GRAY, 0.5: lm.GOLD, 1.0: lm.PURPLE, 2.0: lm.ACCENT, np.inf: lm.GREEN}
labs = {0.0: "$d=0$: a coin", 0.5: "$d=0.5$", 1.0: "$d=1$", 2.0: "$d=2$",
        np.inf: "perfect checker"}
mc_rng = np.random.default_rng(11)
for dd, col in cols.items():
    acc = np.array([bon(n, dd) for n in ns])
    a2.plot(ns, acc, color=col, lw=1.7 if dd != 0 else 1.2,
            ls="-" if dd != 0 else (0, (3, 2)))
    off = {np.inf: 0.03, 2.0: -0.025}.get(dd, 0.0)
    a2.text(70, acc[-1] + off, labs[dd], color=col, fontsize=7.5, va="center")
    for n in (4, 16):
        C = mc_rng.random((100000, n)) < P
        if np.isinf(dd):
            m = C.any(1).mean()
        else:
            S = mc_rng.standard_normal((100000, n)) + dd * C
            m = C[np.arange(100000), S.argmax(1)].mean()
        a2.plot(n, m, "o", ms=4.2, color=col, mec="white", mew=0.7, zorder=4)
a2.set_xscale("log", base=2)
a2.set_xticks([1, 2, 4, 8, 16, 32, 64])
a2.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
a2.set_xlim(0.9, 64)
a2.set_ylim(0.2, 1.03)
a2.spines["bottom"].set_bounds(1, 64)
a2.set_xlabel("candidates sampled, $n$")
a2.set_ylabel("P(kept answer is correct)")
a2.set_title("(b) best of $n$, judged", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_verifier")
