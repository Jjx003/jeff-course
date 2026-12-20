"""Ch 3: regressional Goodhart -- the winner's curse of best-of-n.

True reward T ~ N(0,1); proxy (reward-model score) P = T + eps with
eps ~ N(0,1) independent, so corr(T, P) = 1/sqrt(2) and the proxy orders a
random pair correctly 75% of the time. (a) 2,000 seeded draws; the 20 with
the highest proxy are highlighted. E[T | P] = P/2 (solid) vs. the line T = P.
(b) Best-of-n selection by the proxy: the winner's expected proxy score
sqrt(2) m_n and expected true reward m_n / sqrt(2), where m_n = E[max of n
standard normals] (numerical integration); dots are Monte Carlo (20,000
seeded trials). Also shown: selecting by the true reward (m_n). The x-axis
is the KL divergence of the best-of-n distribution from the base,
log n - (n - 1)/n.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(7)
T = rng.standard_normal(2000)
P = T + rng.standard_normal(2000)
top = np.argsort(P)[-20:]
print("top-20: mean P %.2f, mean T %.2f" % (P[top].mean(), T[top].mean()))

fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.3))
a1.scatter(P, T, s=3, color=lm.GRAY, alpha=0.35, lw=0)
a1.scatter(P[top], T[top], s=14, color=lm.CORAL, edgecolor="white", lw=0.4, zorder=3)
g = np.linspace(-5, 5, 10)
a1.plot(g, g, color=lm.INK, lw=0.7, ls=(0, (3, 2)))
a1.plot(g, g / 2, color=lm.ACCENT, lw=1.6)
a1.text(1.15, 2.85, "$T = P$", fontsize=7.5, color=lm.INK)
lm.annotate(a1, "$\\mathbb{E}[T \\mid P] = P/2$", xy=(-3.4, -1.7), xytext=(-2.2, -3.25),
            color=lm.ACCENT)
lm.annotate(a1, "top 20 by proxy:\nproxy %.1f, true %.1f" % (P[top].mean(), T[top].mean()),
            xy=(P[top].mean(), T[top].mean()), xytext=(-4.6, 2.6), color=lm.CORAL)
a1.set_xlim(-5, 5.4)
a1.set_ylim(-3.6, 3.8)
a1.set_xlabel("proxy score $P$ (reward model)")
a1.set_ylabel("true reward $T$")
a1.text(0, 1.14, "(a) the best-scoring are the luckiest", transform=a1.transAxes, fontsize=8.5)

f = lambda x, n: x * n * norm.pdf(x) * norm.cdf(x) ** (n - 1)
ns = np.unique(np.round(np.logspace(0, np.log10(2048), 60)).astype(int))
mn = np.array([quad(f, -12, 12, args=(n,))[0] for n in ns])
kl = np.log(ns) - (ns - 1) / ns
a2.plot(kl, np.sqrt(2) * mn, color=lm.PURPLE, lw=1.8)
a2.plot(kl, mn, color=lm.GREEN, lw=1.2, ls=(0, (4, 2)))
a2.plot(kl, mn / np.sqrt(2), color=lm.CORAL, lw=1.8)
nd = np.array([2, 4, 16, 64, 256, 1024])
for n in nd:
    Tt = rng.standard_normal((20000, n))
    Pp = Tt + rng.standard_normal((20000, n))
    i = Pp.argmax(1)
    kk = np.log(n) - (n - 1) / n
    a2.scatter([kk, kk], [Pp.max(1).mean(), Tt[np.arange(20000), i].mean()], s=12,
               color=[lm.PURPLE, lm.CORAL], edgecolor="white", lw=0.5, zorder=3)
a2.text(6.8, np.sqrt(2) * mn[-1], "what the reward\nmodel promises", color=lm.PURPLE,
        fontsize=7.5, va="center")
a2.text(6.8, mn[-1] + 0.05, "if we could select\non the truth", color=lm.GREEN, fontsize=7.5, va="center")
a2.text(6.8, mn[-1] / np.sqrt(2) - 0.15, "what we get", color=lm.CORAL, fontsize=7.5, va="center")
a2.set_xlim(0, 9.6)
a2.set_ylim(0, 5.0)
a2.spines["bottom"].set_bounds(0, kl[-1])
a2.set_xticks([0, 2, 4, 6])
sec = a2.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
sel = [1, 4, 16, 64, 256, 1024]
sec.set_xticks([np.log(n) - (n - 1) / n for n in sel])
sec.set_xticklabels([str(n) for n in sel], fontsize=7)
sec.spines["top"].set_visible(True)
sec.spines["top"].set_bounds(0, kl[-1])
a2.text(-0.15, 1.035, "$n$ =", transform=a2.get_xaxis_transform(), ha="right", fontsize=7)
a2.set_xlabel("optimisation pressure: KL from the base (nats)")
a2.set_ylabel("expected score of the winner")
a2.text(0, 1.14, "(b) best of $n$", transform=a2.transAxes, fontsize=8.5)
lm.save(fig, __file__, "ch03_winners")
