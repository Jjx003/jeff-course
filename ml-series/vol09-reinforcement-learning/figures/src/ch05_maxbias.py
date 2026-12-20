"""Ch05: the maximum of noisy estimates is biased upwards.

Each of M actions has a true value; its estimate is the true value plus
independent N(0, 1) noise. Monte Carlo with 200,000 draws (seeded).
(a) M = 10, all true values 0: histogram of one estimate vs the max of all ten.
(b) bias of two estimators of max_a q(a), against M:
    single  : max_a Q(a)
    double  : Q_B(argmax_a Q_A(a)) with two independent sets of estimates
    for equal true values (solid) and true values spread evenly over [-1, 0]
    (dashed; true max is 0).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

rng = np.random.default_rng(0)
N = 200_000
noise = rng.normal(size=(N, 10))
mx = noise.max(1)
print("M=10, equal: E[max] = %.3f (one estimate mean %.3f)" % (mx.mean(), noise[:, 0].mean()))
print("M=2 E[max] = %.4f vs 1/sqrt(pi) = %.4f" % (noise[:, :2].max(1).mean(), 1 / np.sqrt(np.pi)))

Ms = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50])
res = {}
for spread in (False, True):
    single, double = [], []
    for M in Ms:
        q = np.linspace(-1, 0, M) if (spread and M > 1) else np.zeros(M)
        QA = q + rng.normal(size=(N // 4, M))
        QB = q + rng.normal(size=(N // 4, M))
        single.append(QA.max(1).mean() - q.max())
        double.append(QB[np.arange(N // 4), QA.argmax(1)].mean() - q.max())
    res[spread] = (np.array(single), np.array(double))
    print("spread" if spread else "equal ", "single:", res[spread][0][[1, 3, 7, 14]].round(3),
          "double:", res[spread][1][[1, 3, 7, 14]].round(3))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45))
fig.subplots_adjust(wspace=0.3)
bins = np.linspace(-4, 5, 73)
a1.hist(noise[:, 0], bins=bins, density=True, color=lm.GRAY, alpha=0.45, lw=0)
a1.hist(mx, bins=bins, density=True, color=lm.CORAL, alpha=0.55, lw=0)
a1.axvline(0, color=lm.INK, lw=0.9)
a1.axvline(mx.mean(), color=lm.CORAL, lw=1.1, ls=(0, (3, 2)))
a1.text(-3.8, 0.33, "one estimate\n(unbiased)", color="#666666", fontsize=7.5)
a1.text(3.05, 0.22, "max of ten\nestimates", color=lm.CORAL, fontsize=7.5)
lm.annotate(a1, "true value of\nevery action", xy=(0, 0.6), xytext=(-3.6, 0.62))
lm.annotate(a1, f"average {mx.mean():.2f}", xy=(mx.mean(), 0.45), xytext=(2.4, 0.72),
            color=lm.CORAL)
a1.set_xlim(-4, 5); a1.set_ylim(0, 0.8)
a1.set_xlabel("estimated value"); a1.set_ylabel("density")
a1.set_title("(a) ten actions, all truly worth 0", fontsize=8.5)

s1, d1 = res[False]; s2, d2 = res[True]
a2.axhline(0, color="#999999", lw=0.6)
a2.plot(Ms, s1, color=lm.CORAL, lw=1.8)
a2.plot(Ms, d1, color=lm.ACCENT, lw=1.8)
a2.plot(Ms, s2, color=lm.CORAL, lw=1.2, ls=(0, (4, 2)))
a2.plot(Ms, d2, color=lm.ACCENT, lw=1.2, ls=(0, (4, 2)))
a2.text(50, s1[-1] + 0.1, "single estimator $\\max_a Q(a)$", color=lm.CORAL, fontsize=7.5,
        ha="right", va="bottom")
a2.text(50, d1[-1] + 0.08, "double estimator", color=lm.ACCENT, fontsize=7.5, ha="right",
        va="bottom")
a2.text(50, -0.52, "(dashed: true values spread over $[-1,0]$)", color="#666666",
        fontsize=7, ha="right", va="top")
a2.set_xlim(1, 50); a2.set_ylim(-0.95, 2.75)
a2.set_xlabel("number of actions $M$"); a2.set_ylabel("bias (estimate $-$ true max)")
a2.set_title("(b) the bias grows with the number of actions", fontsize=8.5)
lm.save(fig, __file__, "ch05_maxbias")
