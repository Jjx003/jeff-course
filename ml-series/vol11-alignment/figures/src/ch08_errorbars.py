"""Ch 8: a benchmark score is an estimate, with two layers of noise.

(a) Half-width of a 95% confidence interval, 1.96 sqrt(p(1-p)/n), in
percentage points, against the number of questions n, for two accuracies.
Marked: the sizes of three well-known test sets (HumanEval 164 problems,
GSM8K test 1,319, MMLU test 14,042) at p = 0.5.
(b) Law of total variance for a score averaged over k sampled answers per
question: Var = (Var_q[p_q] + E_q[p_q(1 - p_q)] / k) / n, with n = 500 and
per-question solve rates p_q ~ Beta(0.6, 0.4) (mean 0.6, variance 0.12).
Dots: seeded simulation, 3,000 replications of the whole benchmark per k.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2, gridspec_kw=dict(wspace=0.32))

n = np.logspace(np.log10(50), np.log10(30000), 300)
for p, c, lab, xy in [(0.5, lm.ACCENT, "accuracy $p = 0.5$", (56, 14.4)),
                      (0.95, lm.GREEN, "accuracy $p = 0.95$", (56, 0.9))]:
    h = 100 * 1.96 * np.sqrt(p * (1 - p) / n)
    a1.plot(n, h, color=c, lw=1.8)
    a1.text(*xy, lab, color=c, fontsize=7.8)
for nn, name, xt in [(164, "HumanEval, 164\nproblems: $\\pm%.1f$", (330, 11.3)),
                     (1319, "GSM8K test, 1,319\nproblems: $\\pm%.1f$", (1700, 7.6)),
                     (14042, "MMLU test, 14,042\nquestions: $\\pm%.1f$", (2600, 3.9))]:
    h = 100 * 1.96 * np.sqrt(0.25 / nn)
    a1.plot(nn, h, "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.7, zorder=4)
    lm.annotate(a1, name % h, xy=(nn, h), xytext=xt)
a1.set_xscale("log")
a1.set_xlim(50, 30000); a1.set_ylim(0, 16)
a1.set_xlabel("number of questions $n$")
a1.set_ylabel("95% interval half-width (points)")
a1.set_title("(a) error bars shrink like $1/\\sqrt{n}$", loc="left", fontsize=8.5)

# (b)
N = 500; a, b = 0.6, 0.4
m = a / (a + b); vp = m * (1 - m) / (a + b + 1); ep = m * (1 - m) - vp
k = np.arange(1, 41)
se = 100 * np.sqrt((vp + ep / k) / N)
floor = 100 * np.sqrt(vp / N)
a2.axhline(floor, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
a2.text(40, floor - 0.06, "floor: which questions\nwere chosen", fontsize=7.3, color=lm.GRAY,
        ha="right", va="top")
a2.plot(k, se, color=lm.CORAL, lw=1.8)
rng = np.random.default_rng(8)
ks = [1, 2, 4, 8, 16, 32]
sim = []
for kk in ks:
    sc = np.empty(3000)
    for r in range(3000):
        pq = rng.beta(a, b, N)
        sc[r] = (rng.binomial(kk, pq) / kk).mean()
    sim.append(100 * sc.std())
a2.plot(ks, sim, "o", ms=4.2, color=lm.CORAL, mec="white", mew=0.7, zorder=4)
lm.annotate(a2, "one answer per question:\n$\\sqrt{\\bar p(1-\\bar p)/n}$", xy=(1, se[0]),
            xytext=(5, 2.13))
a2.fill_between(k, floor, se, color=lm.CORAL, alpha=0.12, lw=0)
a2.text(9, 1.78, "noise from sampling\nthe answers", fontsize=7.3, color=lm.CORAL)
a2.set_xlim(0, 41); a2.set_ylim(1.3, 2.3)
a2.set_xlabel("sampled answers per question $k$")
a2.set_ylabel("standard error (points)")
a2.set_title("(b) $n = 500$ questions, $k$ samples each", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_errorbars")
